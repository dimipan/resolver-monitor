"""Per-behaviour breakdown of the frozen HiddenKeyRooms monitors on the test split.

For every behaviour (the majority scripted mode in each window) and every seed, this reports
- recall on stalled windows and false alarms on productive windows, for every monitor,
- AUROC within the behaviour, where it has both stalled and productive windows,
- for the label-free resolver, why stalled windows were missed: the entropy gate was closed,
  or the window's learned information was above the alarm level tau,
- the learned information on stalled windows, split into windows with no reading at all
  (the kind of window tau is calibrated on) and windows with readings that carried no
  information (for example rereading a room already ruled out).

Only graded windows are used (the answer is still open, label 0 or 1), as in the paper's
recall and false-alarm figures. No model is retrained: the frozen artifacts of each seed score
the stored test split.

    python scripts/per_behaviour.py --runs runs --seeds 0,1,2,3,4
    python scripts/per_behaviour.py --runs runs --seeds 0 --split val

Writes <out>/per_behaviour_long.csv (one row per seed, behaviour and monitor),
<out>/per_behaviour.md (mean and standard deviation over seeds) and <out>/per_behaviour.json.
If a seed has artifacts/evaluation/metrics.json, its stored per-behaviour recall and false
alarm rates are compared with the ones computed here.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stalllearn import baselines as B
from stalllearn.evaluation import auc, deployment_scores
from stalllearn.features import FEATURE_SLICES
from stalllearn.frozen import FrozenMonitors
from stalllearn.policies import DEFAULT_HOLDOUT

LF = "resolver_yield_lf"
UNSEEN_Q = (0.75, 0.85)


def _rate(mask_num, mask_den):
    n = int(mask_den.sum())
    return (float((mask_num & mask_den).sum()) / n) if n else None


def _median(x):
    return float(np.median(x)) if len(x) else None


def seed_rows(run_dir, split):
    d = dict(np.load(run_dir / "data" / f"{split}.npz"))
    fm = FrozenMonitors(run_dir / "artifacts")
    r = fm.score(d)
    W, ends = int(d["window"]), np.asarray(d["win_end"], np.int64)
    lab = np.asarray(d["win_label"])
    graded = lab >= 0
    mode = np.asarray(d["win_mode_eff"]).astype(str)
    q = np.asarray(d["ep_noise_q"])[np.asarray(d["win_episode"])]
    no_reading_step = d["step_X"][:, FEATURE_SLICES["observed_room"].start] == 1
    silent = B.window_sum(no_reading_step.astype(float), ends, W) >= W - 1e-9
    # stored thresholds are on the stall score, which is minus the window information:
    # the monitor alarms when the learned information is at or below tau_lf
    tau_lf = -float(fm.thresholds[LF])
    open_lf = np.asarray(r["open_lf"])[ends]
    learned = np.asarray(r["learned_sum"])
    al_lf = np.asarray(r["alarms"][LF], bool)
    agree = float(np.mean((open_lf & (learned <= tau_lf))[graded] == al_lf[graded]))
    if agree < 1.0:
        print(f"{run_dir.name}: warning, gate and level explain only {100 * agree:.2f}% of label-free alarms")

    rows = []
    groups = [(m, mode == m) for m in sorted(np.unique(mode))]
    groups += [("all, seen q", np.isin(q, UNSEEN_Q, invert=True)), ("all, unseen q", np.isin(q, UNSEEN_Q)),
               ("all", np.ones(len(lab), bool))]
    for name, g in groups:
        k = g & graded
        stall, prod = k & (lab == 1), k & (lab == 0)
        base = dict(behaviour=name, held_out=name in DEFAULT_HOLDOUT, graded_windows=int(k.sum()),
                    stall_share=_rate(lab == 1, k))
        for key, label, _ in fm.monitors:
            al = np.asarray(r["alarms"][key], bool)
            sc = deployment_scores(d, r["scores"][key])
            row = dict(base, monitor=key, monitor_name=label,
                       recall=_rate(al, stall), false_alarm=_rate(al, prod),
                       auroc=auc(lab[k], sc[k]) if stall.sum() >= 10 and prod.sum() >= 10 else None)
            if key == LF:
                miss = stall & ~al
                row.update(
                    tau=tau_lf,
                    missed_gate_closed=_rate(~open_lf, miss) if miss.any() else None,
                    missed_above_tau=_rate(open_lf & (learned > tau_lf), miss) if miss.any() else None,
                    stall_windows_silent=int((stall & silent).sum()),
                    stall_windows_with_readings=int((stall & ~silent).sum()),
                    learned_median_stall_silent=_median(learned[stall & silent]),
                    learned_median_stall_readings=_median(learned[stall & ~silent]),
                    learned_median_productive=_median(learned[prod]),
                    above_tau_stall_silent=_rate(learned > tau_lf, stall & silent),
                    above_tau_stall_readings=_rate(learned > tau_lf, stall & ~silent),
                    recall_stall_silent=_rate(al, stall & silent),
                    recall_stall_readings=_rate(al, stall & ~silent))
            rows.append(row)
    return rows


def crosscheck(run_dir, rows):
    """Compare per-behaviour recall and false alarms with the stored evaluation, if present."""
    path = run_dir / "artifacts" / "evaluation" / "metrics.json"
    if not path.exists():
        return None
    stored = json.loads(path.read_text()).get("methods", {})
    worst = 0.0
    for row in rows:
        by_mode = stored.get(row["monitor"], {}).get("alarm_rate_by_mode", {}).get(row["behaviour"])
        if not by_mode:
            continue
        for ours, theirs in (("recall", "recall_on_stall"), ("false_alarm", "false_alarm_on_productive")):
            if row[ours] is not None and by_mode.get(theirs) is not None:
                worst = max(worst, abs(row[ours] - by_mode[theirs]))
    return worst


def summarise(rows, fields):
    out = {}
    for row in rows:
        key = (row["behaviour"], row["monitor"])
        acc = out.setdefault(key, dict(behaviour=row["behaviour"], monitor=row["monitor"],
                                       monitor_name=row["monitor_name"], held_out=row["held_out"],
                                       values={f: [] for f in fields}))
        for f in fields:
            if row.get(f) is not None:
                acc["values"][f].append(float(row[f]))
    for acc in out.values():
        acc["mean"] = {f: (float(np.mean(v)) if v else None) for f, v in acc["values"].items()}
        acc["std"] = {f: (float(np.std(v)) if len(v) > 1 else None) for f, v in acc["values"].items()}
        acc["seeds"] = max((len(v) for v in acc["values"].values()), default=0)
    return out


def fmt(m, s=None, pct=False, digits=2):
    if m is None:
        return "–"
    if pct:
        return f"{100 * m:.0f}%" + (f" ± {100 * s:.0f}" if s is not None else "")
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if s is not None else "")


def markdown(summary, monitors, behaviours):
    lines = []
    lf = {b: summary.get((b, LF)) for b in behaviours}
    lines += ["## Label-free resolver by behaviour", "",
              "| behaviour | graded windows | stall share | recall | false alarms | AUROC | missed: gate closed "
              "| missed: above τ | recall, silent stalls | recall, stalls with readings "
              "| learned, silent stalls | learned, stalls with readings | learned, productive |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in behaviours:
        a = lf[b]
        if a is None:
            continue
        m, s = a["mean"], a["std"]
        name = b + (" (test only)" if a["held_out"] else "")
        lines.append(f"| {name} | {fmt(m['graded_windows'], digits=0)} | {fmt(m['stall_share'], pct=True)} "
                     f"| {fmt(m['recall'], s['recall'])} | {fmt(m['false_alarm'], s['false_alarm'], pct=True)} "
                     f"| {fmt(m['auroc'], s['auroc'])} | {fmt(m['missed_gate_closed'], pct=True)} "
                     f"| {fmt(m['missed_above_tau'], pct=True)} "
                     f"| {fmt(m['recall_stall_silent'])} | {fmt(m['recall_stall_readings'])} "
                     f"| {fmt(m['learned_median_stall_silent'], digits=3)} "
                     f"| {fmt(m['learned_median_stall_readings'], digits=3)} "
                     f"| {fmt(m['learned_median_productive'], digits=3)} |")
    tau = next((a["mean"].get("tau") for a in lf.values() if a), None)
    lines += ["", f"τ (label-free alarm level, mean over seeds): {fmt(tau, digits=3)} bits. Learned values are "
              "medians of the windowed learned information in bits. Silent stalls contain no reading. "
              "Stalls with readings contain at least one reading that carried no information.", ""]
    for metric, title, pct in (("recall", "Recall on stalled windows", False),
                               ("false_alarm", "False alarms on productive windows", True),
                               ("auroc", "AUROC within behaviour", False)):
        lines += [f"## {title}", "", "| behaviour | " + " | ".join(n for _, n, _ in monitors) + " |",
                  "|---|" + "---|" * len(monitors)]
        for b in behaviours:
            cells = []
            for key, _, _ in monitors:
                a = summary.get((b, key))
                cells.append(fmt(a["mean"][metric], a["std"][metric], pct=pct) if a else "–")
            held = summary.get((b, LF), {}).get("held_out", False)
            lines.append(f"| {b + (' (test only)' if held else '')} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs", help="folder with seed_<n>/artifacts and seed_<n>/data")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="results/per_behaviour")
    args = p.parse_args()

    runs = Path(args.runs)
    all_rows, monitors = [], None
    for s in [x for x in args.seeds.split(",") if x]:
        run_dir = runs / f"seed_{s}"
        if not (run_dir / "artifacts" / "resolver.pt").exists():
            print(f"seed {s}: no artifacts in {run_dir}, skipped")
            continue
        rows = seed_rows(run_dir, args.split)
        for row in rows:
            row["seed"] = int(s)
        all_rows += rows
        monitors = monitors or FrozenMonitors(run_dir / "artifacts").monitors
        diff = crosscheck(run_dir, rows)
        note = "" if diff is None else f", largest difference from stored metrics.json {diff:.4f}"
        print(f"seed {s}: {len(rows)} rows{note}")
    if not all_rows:
        raise SystemExit("no seeds scored")

    fields = sorted({k for r in all_rows for k, v in r.items()
                     if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed"})
    summary = summarise(all_rows, fields)
    behaviours = [b for b in dict.fromkeys(r["behaviour"] for r in all_rows) if not b.startswith("all")]
    behaviours += ["all, seen q", "all, unseen q", "all"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["seed", "behaviour", "held_out", "monitor", "monitor_name"] + fields
    with open(out / "per_behaviour_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    md = markdown(summary, monitors, behaviours)
    (out / "per_behaviour.md").write_text(md + "\n")
    (out / "per_behaviour.json").write_text(json.dumps(
        {f"{b}|{m}": dict(mean=a["mean"], std=a["std"], seeds=a["seeds"], held_out=a["held_out"])
         for (b, m), a in summary.items()}, indent=1))
    print(md)
    print(f"\nwrote {out}/per_behaviour.md, per_behaviour_long.csv, per_behaviour.json")


if __name__ == "__main__":
    main()
