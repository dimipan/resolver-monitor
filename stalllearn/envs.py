"""Hidden-key rooms: a MiniGrid task whose information state is exactly computable.

Layout (14 x 11, walls everywhere else)::

    y=1..3   room A (x 1..3)        room B (x 6..8)
    y=4      doorway A at (2,4)     doorway B at (7,4)
    y=5      corridor x 1..10, locked door (11,5), goal (12,5)
    y=6      doorway C at (2,6)     doorway D at (7,6)
    y=7..9   room C (x 1..3)        room D (x 6..8)

Task frame (given to every monitor): two requirements, KEY (pick up the key)
and EXIT (open the locked door with it and reach the goal).

Latent task variable Z: which room holds the key. It is the only thing the
agent has to *find out*; everything else is execution.

Observation model for Z (the "evidence channel"):
  * Standing in a room, or in its doorway facing into it, observes that room.
  * A CLEAR room returns a deterministic reading: key seen / empty.
  * The single DIM room returns a noisy reading with accuracy q: repeated looks
    are informative until the posterior saturates, then they are not.
  * Trying to pick up at a room's centre is a deterministic probe.

Because the observation model is known, the exact Bayesian posterior over Z is
maintained at every step, and three exact quantities are logged per step:

  * eig_bits   expected information gain of the observation actually taken, computed
               from the prior belief and the observation model BEFORE the outcome is
               known. This is the label quantity: it judges the behaviour, not the luck.
  * kl_bits    Bayesian surprise, KL(b_t || b_{t-1}): how far the belief moved.
  * net_entropy_bits   realised uncertainty reduction, H(b_{t-1}) - H(b_t); can be negative.

Under the model, E[kl] = E[net entropy reduction] = eig, so the last two are noisy
realisations of the first. Monitors never see any of them.
"""
from __future__ import annotations

from collections import deque

import numpy as np

ENV_ID = "TCR-HiddenKeyRooms-v0"
WIDTH, HEIGHT = 14, 11
N_ROOMS = 4
ROOM_NAMES = ("A", "B", "C", "D")
ROOM_X = ((1, 3), (6, 8), (1, 3), (6, 8))
ROOM_Y = ((1, 3), (1, 3), (7, 9), (7, 9))
DOORWAYS = ((2, 4), (7, 4), (2, 6), (7, 6))
INTO_ROOM_DIR = (3, 3, 1, 1)  # MiniGrid dirs: 0 east, 1 south, 2 west, 3 north
CENTRES = ((2, 2), (7, 2), (2, 8), (7, 8))
CORRIDOR_Y = 5
CORRIDOR_X = (1, 10)
DOOR_POS = (11, 5)
GOAL_POS = (12, 5)
DIR_VEC = ((1, 0), (0, 1), (-1, 0), (0, -1))

# Readings on the evidence channel.
R_NONE, R_KEY, R_EMPTY, R_TOUCH_EMPTY, R_PICKED = 0, 1, 2, 3, 4
N_READINGS = 5
# Regions of the map (for monitor features).
REG_CORRIDOR, REG_EXIT = 4, 5  # 0..3 are rooms A..D (interior or doorway)
N_REGIONS = 6


def in_room(x, y, r):
    return ROOM_X[r][0] <= x <= ROOM_X[r][1] and ROOM_Y[r][0] <= y <= ROOM_Y[r][1]


def room_interior_of(x, y):
    for r in range(N_ROOMS):
        if in_room(x, y, r):
            return r
    return None


def region_of(x, y):
    r = room_interior_of(x, y)
    if r is not None:
        return r
    for r, d in enumerate(DOORWAYS):
        if (x, y) == d:
            return r
    if (x, y) in (DOOR_POS, GOAL_POS):
        return REG_EXIT
    return REG_CORRIDOR


def observed_room(x, y, direction):
    """Room observed from pose (x, y, dir), or None."""
    r = room_interior_of(x, y)
    if r is not None:
        return r
    for r, d in enumerate(DOORWAYS):
        if (x, y) == d and direction == INTO_ROOM_DIR[r]:
            return r
    return None


def likelihood(reading, room, dim, q, n=N_ROOMS):
    """P(reading | Z = z) for every z, given the observed room."""
    hit = np.zeros(n)
    hit[room] = 1.0
    if reading in (R_KEY, R_PICKED):
        if dim and reading == R_KEY:
            return np.where(hit > 0, q, 1.0 - q)
        return hit
    if reading == R_EMPTY:
        if dim:
            return np.where(hit > 0, 1.0 - q, q)
        return 1.0 - hit
    if reading == R_TOUCH_EMPTY:
        return 1.0 - hit
    return np.ones(n)


def expected_gain(belief, room, deterministic, q):
    """Expected information gain (bits) of observing `room` given `belief`.

    deterministic=True for a clear-room look or a touch; otherwise a dim look with accuracy q."""
    h = entropy_bits(belief)
    exp_h = 0.0
    for reading in (R_KEY, R_EMPTY):
        lik = likelihood(reading, room, dim=not deterministic, q=q, n=len(belief))
        p_o = float(np.sum(belief * lik))
        if p_o > 0:
            exp_h += p_o * entropy_bits(belief * lik / p_o)
    return max(0.0, h - exp_h)


def bayes_update(belief, lik):
    post = belief * lik
    s = post.sum()
    if s <= 0:  # impossible reading under the model; should not happen
        return belief.copy()
    return post / s


def kl_bits(p, q):
    """KL(p || q) in bits, with 0 log 0 = 0."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = p > 0
    return float(np.sum(p[m] * (np.log2(p[m]) - np.log2(np.maximum(q[m], 1e-300)))))


def entropy_bits(p):
    p = np.asarray(p, dtype=float)
    m = p > 0
    return float(-np.sum(p[m] * np.log2(p[m])))


def _make_env_class():
    from minigrid.core.grid import Grid
    from minigrid.core.mission import MissionSpace
    from minigrid.core.world_object import Door, Goal, Key, Wall
    from minigrid.minigrid_env import MiniGridEnv

    class HiddenKeyRoomsEnv(MiniGridEnv):
        """See module docstring. `noise_levels` lists the dim-room accuracies q
        sampled per episode (train and test can use different sets)."""

        def __init__(self, noise_levels=(0.75,), max_steps=120, **kwargs):
            self.noise_levels = tuple(float(q) for q in noise_levels)
            mission = MissionSpace(mission_func=lambda: "find the key, open the door, reach the goal")
            super().__init__(mission_space=mission, width=WIDTH, height=HEIGHT,
                             max_steps=max_steps, see_through_walls=False, **kwargs)

        # -- world generation -------------------------------------------------
        def _gen_grid(self, width, height):
            self.grid = Grid(width, height)
            for x in range(width):
                for y in range(height):
                    self.grid.set(x, y, Wall())
            for r in range(N_ROOMS):
                for x in range(ROOM_X[r][0], ROOM_X[r][1] + 1):
                    for y in range(ROOM_Y[r][0], ROOM_Y[r][1] + 1):
                        self.grid.set(x, y, None)
                self.grid.set(*DOORWAYS[r], None)
            for x in range(CORRIDOR_X[0], CORRIDOR_X[1] + 1):
                self.grid.set(x, CORRIDOR_Y, None)
            self.key_room = int(self.np_random.integers(N_ROOMS))
            self.dim_room = int(self.np_random.integers(N_ROOMS))
            self.noise_q = float(self.noise_levels[int(self.np_random.integers(len(self.noise_levels)))])
            self.put_obj(Key("yellow"), *CENTRES[self.key_room])
            self.put_obj(Door("yellow", is_locked=True), *DOOR_POS)
            self.put_obj(Goal(), *GOAL_POS)
            self.agent_pos = (int(self.np_random.integers(CORRIDOR_X[0], CORRIDOR_X[1] + 1)), CORRIDOR_Y)
            self.agent_dir = int(self.np_random.integers(4))
            self.mission = "find the key, open the door, reach the goal"

        def reset(self, *, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            self.belief = np.full(N_ROOMS, 1.0 / N_ROOMS)
            self.units_seen = set()
            self.forced_dim_readings = deque()  # controlled tests only: scripted dim-room readings
            info = dict(info)
            info.update(self._snapshot())
            return obs, info

        def _snapshot(self):
            return dict(belief=self.belief.copy(), key_room=self.key_room,
                        dim_room=self.dim_room, noise_q=self.noise_q)

        # -- evidence channel ---------------------------------------------------
        def _reading_for(self, room):
            dim = room == self.dim_room
            truth = room == self.key_room and self.carrying is None
            if not dim:
                return R_KEY if truth else R_EMPTY
            if self.forced_dim_readings:
                return self.forced_dim_readings.popleft()
            correct = self.np_random.random() < self.noise_q
            return (R_KEY if truth else R_EMPTY) if correct else (R_EMPTY if truth else R_KEY)

        def step(self, action):
            had_key = self.carrying is not None
            front = tuple(int(v) for v in self.front_pos)
            pose_before = (int(self.agent_pos[0]), int(self.agent_pos[1]), int(self.agent_dir))
            obs, reward, terminated, truncated, info = super().step(action)
            x, y, d = int(self.agent_pos[0]), int(self.agent_pos[1]), int(self.agent_dir)
            picked = (not had_key) and self.carrying is not None

            room, reading = None, R_NONE
            if int(action) == 3 and front in CENTRES:  # pickup attempt at a room centre
                r = CENTRES.index(front)
                if room_interior_of(pose_before[0], pose_before[1]) == r:
                    room, reading = r, (R_PICKED if picked else R_TOUCH_EMPTY)
            if room is None:
                r = observed_room(x, y, d)
                if r is not None:
                    room, reading = r, self._reading_for(r)

            prior = self.belief.copy()
            eig = 0.0
            if room is not None and not had_key:
                deterministic = reading in (R_PICKED, R_TOUCH_EMPTY) or room != self.dim_room
                eig = expected_gain(prior, room, deterministic, self.noise_q)
                lik = likelihood(reading, room, room == self.dim_room, self.noise_q)
                self.belief = bayes_update(self.belief, lik)
            if picked:
                self.belief = np.eye(N_ROOMS)[self.key_room]

            unit_new = False
            if room is not None:
                kind = "key" if reading in (R_KEY, R_PICKED) else ("touch" if reading == R_TOUCH_EMPTY else "empty")
                unit = (room, kind)
                unit_new = unit not in self.units_seen
                self.units_seen.add(unit)

            door = self.grid.get(*DOOR_POS)
            info = dict(info)
            info.update(self._snapshot())
            info.update(
                prior=prior, observed_room=-1 if room is None else room, reading=reading,
                kl_bits=kl_bits(self.belief, prior), eig_bits=eig,
                net_entropy_bits=entropy_bits(prior) - entropy_bits(self.belief),
                entropy_bits=entropy_bits(self.belief),
                prior_entropy_bits=entropy_bits(prior), gain=int(picked or terminated),
                key_open_before=int(not had_key), key_open=int(self.carrying is None),
                door_open=int(door is not None and door.is_open), unit_new=int(unit_new),
                x=x, y=y, direction=d,
            )
            return obs, reward, terminated, truncated, info

    return HiddenKeyRoomsEnv


_ENV_CLASS = None


def env_class():
    global _ENV_CLASS
    if _ENV_CLASS is None:
        _ENV_CLASS = _make_env_class()
    return _ENV_CLASS


def make_env(noise_levels=(0.75,), max_steps=120):
    return env_class()(noise_levels=noise_levels, max_steps=max_steps)


def register():
    import gymnasium as gym
    if ENV_ID not in gym.registry:
        gym.register(id=ENV_ID, entry_point="stalllearn.envs:HiddenKeyRoomsEnv")


def __getattr__(name):  # lets gymnasium's entry point resolve the lazily built class
    if name == "HiddenKeyRoomsEnv":
        return env_class()
    raise AttributeError(name)
