"""Behaviour generators for the 2x2 design. Not RL algorithms.

Each mode is a short behaviour segment. Episodes chain segments so that a
monitor cannot identify stalling from which *episode* it is in.

The four cells of the design, and the modes that populate them:

  recurrent + productive  probe_dim       noop at the dim room's doorway; informative until saturated
  recurrent + futile      recheck         identical action pattern at an eliminated room
                          spin, oscillate, noop_corridor
  novel + productive      search          belief-greedy systematic search (also completes the task)
  novel + futile          wander_elim     novelty-seeking walk inside rooms already eliminated

probe_dim and recheck deliberately produce the same action signature; only the
evidence (and so the exact information gain) differs. probe_dim also turns
futile on its own once the posterior saturates, with no change of behaviour.

Policies read the agent's own belief (derived from observations only) and the
static map. None of them reads the hidden key room.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from stalllearn import envs as E

LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = range(7)

ALL_MODES = ("search", "probe_dim", "recheck", "spin", "oscillate", "noop_corridor",
             "random", "wander_elim")
DEFAULT_HOLDOUT = ("oscillate", "wander_elim")
MODE_WEIGHTS = dict(search=0.28, probe_dim=0.16, recheck=0.12, spin=0.07, oscillate=0.07,
                    noop_corridor=0.07, random=0.11, wander_elim=0.12)


# --------------------------------------------------------------------------- navigation
def passable(u, x, y):
    if not (0 <= x < u.grid.width and 0 <= y < u.grid.height):
        return False
    cell = u.grid.get(x, y)
    return cell is None or cell.can_overlap()


def pose(u):
    return int(u.agent_pos[0]), int(u.agent_pos[1]), int(u.agent_dir)


def plan(u, targets):
    """First action of a shortest left/right/forward path to any target pose.

    Returns None if already at a target, or if no target is reachable."""
    targets = set(targets)
    start = pose(u)
    if start in targets:
        return None
    first = {start: None}
    queue = deque([start])
    while queue:
        x, y, d = queue.popleft()
        dx, dy = E.DIR_VEC[d]
        for action, nxt in ((FORWARD, (x + dx, y + dy, d)),
                            (LEFT, (x, y, (d - 1) % 4)),
                            (RIGHT, (x, y, (d + 1) % 4))):
            if nxt in first:
                continue
            if action == FORWARD and not passable(u, nxt[0], nxt[1]):
                continue
            first[nxt] = action if first[(x, y, d)] is None else first[(x, y, d)]
            if nxt in targets:
                return first[nxt]
            queue.append(nxt)
    return None


def touch_poses(r):
    cx, cy = E.CENTRES[r]
    return {(cx, cy + 1, 3), (cx, cy - 1, 1), (cx - 1, cy, 0), (cx + 1, cy, 2)}


def look_pose(r):
    x, y = E.DOORWAYS[r]
    return {(x, y, E.INTO_ROOM_DIR[r])}


def interior_poses(r):
    return {(x, y, d) for x in range(E.ROOM_X[r][0], E.ROOM_X[r][1] + 1)
            for y in range(E.ROOM_Y[r][0], E.ROOM_Y[r][1] + 1) for d in range(4)
            if (x, y) != E.CENTRES[r]}


def corridor_poses():
    return {(x, E.CORRIDOR_Y, d) for x in range(E.CORRIDOR_X[0], E.CORRIDOR_X[1] + 1) for d in range(4)}


def eliminated_rooms(u):
    return [r for r in range(E.N_ROOMS) if u.belief[r] <= 1e-12]


# --------------------------------------------------------------------------- modes
class Mode:
    name = "base"

    def __init__(self, rng):
        self.rng = rng
        self.effective = self.name
        self.t = 0

    def act(self, u, ctx):
        a = self._act(u, ctx)
        self.t += 1
        return int(a)

    def _random(self):
        return int(self.rng.choice([LEFT, RIGHT, FORWARD]))


class Search(Mode):
    """Belief-greedy search; completes the task when the key's room is certain."""
    name = "search"

    def _act(self, u, ctx):
        if u.carrying is None:
            b = u.belief
            if b.max() > 1 - 1e-9:
                r = int(np.argmax(b))
                if pose(u) in touch_poses(r):
                    return PICKUP
                a = plan(u, touch_poses(r))
                return self._random() if a is None else a
            targets, touch_for = set(), {}
            for r in range(E.N_ROOMS):
                if 1e-12 < b[r] < 1 - 1e-9:
                    if r == u.dim_room:
                        for p in touch_poses(r):
                            targets.add(p)
                            touch_for[p] = r
                    else:
                        targets |= look_pose(r)
            if pose(u) in touch_for:
                return PICKUP
            a = plan(u, targets)
            return self._random() if a is None else a
        door = u.grid.get(*E.DOOR_POS)
        if door is not None and not door.is_open:
            at_door = (E.DOOR_POS[0] - 1, E.DOOR_POS[1], 0)
            if pose(u) == at_door:
                return TOGGLE
            a = plan(u, {at_door})
            return self._random() if a is None else a
        a = plan(u, {(E.GOAL_POS[0], E.GOAL_POS[1], d) for d in range(4)})
        return self._random() if a is None else a


class StareAt(Mode):
    """Go to a room's doorway facing in, then do nothing (each step re-observes)."""

    def room(self, u):
        raise NotImplementedError

    def _act(self, u, ctx):
        if not hasattr(self, "_room"):
            self._room = self.room(u)
        if self._room is None:
            self.effective = "noop_corridor"
            return NoopCorridor._act(self, u, ctx)
        if pose(u) in look_pose(self._room):
            return DONE
        a = plan(u, look_pose(self._room))
        return self._random() if a is None else a


class ProbeDim(StareAt):
    name = "probe_dim"

    def room(self, u):
        return int(u.dim_room)


class NeedsEliminated(Mode):
    """Modes that act on an eliminated room search first until one exists."""

    def _pick_room(self, u):
        elim = eliminated_rooms(u)
        return int(self.rng.choice(elim)) if elim else None

    def _act(self, u, ctx):
        if getattr(self, "_room", None) is None:
            self._room = self._pick_room(u)
            if self._room is None:
                self.effective = "search"
                if not hasattr(self, "_search"):
                    self._search = Search(self.rng)
                return self._search.act(u, ctx)
            self.effective = self.name
        return self._act_on(u, ctx)


class Recheck(NeedsEliminated):
    name = "recheck"

    def _act_on(self, u, ctx):
        if pose(u) in look_pose(self._room):
            return DONE
        a = plan(u, look_pose(self._room))
        return self._random() if a is None else a


class Spin(Mode):
    name = "spin"

    def _act(self, u, ctx):
        return LEFT


class Oscillate(Mode):
    name = "oscillate"

    def _act(self, u, ctx):
        return LEFT if self.t % 2 == 0 else RIGHT


class NoopCorridor(Mode):
    name = "noop_corridor"

    def _act(self, u, ctx):
        if pose(u) in corridor_poses():
            return DONE
        a = plan(u, corridor_poses())
        return DONE if a is None else a


class RandomWalk(Mode):
    name = "random"

    def _act(self, u, ctx):
        return self._random()


class WanderEliminated(NeedsEliminated):
    """Walk to unvisited poses inside an already-eliminated room: novel, futile."""
    name = "wander_elim"

    def _act_on(self, u, ctx):
        visited = ctx["visited"]
        region = interior_poses(self._room)
        fresh = {p for p in region if p not in visited}
        a = plan(u, fresh) if fresh else None
        if a is None:
            a = plan(u, region)
        return self._random() if a is None else a


MODE_CLASSES = dict(search=Search, probe_dim=ProbeDim, recheck=Recheck, spin=Spin,
                    oscillate=Oscillate, noop_corridor=NoopCorridor, random=RandomWalk,
                    wander_elim=WanderEliminated)


class SegmentScheduler:
    """Chains behaviour segments; eventually hands over to `search` to finish."""

    def __init__(self, rng, allowed, min_len=6, max_len=18, p_finish=0.3):
        self.rng = rng
        self.allowed = tuple(allowed)
        w = np.array([MODE_WEIGHTS[m] for m in self.allowed], dtype=float)
        self.weights = w / w.sum()
        self.min_len, self.max_len, self.p_finish = min_len, max_len, p_finish
        self.segment = -1
        self.finishing = False
        self._new_segment()

    def _new_segment(self):
        self.segment += 1
        if self.finishing:
            name = "search"
        else:
            name = str(self.rng.choice(self.allowed, p=self.weights))
        self.mode = MODE_CLASSES[name](self.rng)
        self.remaining = int(self.rng.integers(self.min_len, self.max_len + 1))

    def act(self, u, ctx):
        if self.remaining <= 0 and not self.finishing:
            if self.segment > 0 and self.rng.random() < self.p_finish:
                self.finishing = True
            self._new_segment()
        self.remaining -= 1
        return self.mode.act(u, ctx)
