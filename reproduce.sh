#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

ant=antmaze-medium-navigate-v0
teleport=pointmaze-teleport-navigate-v0
seeds=(0 1 2 3 4)

evaluate() {
  local root="$1" holdout="$2" run
  for seed in "${seeds[@]}"; do
    run="$root/seed_$seed"
    python scripts/04_evaluate.py --data "$run/data/test.npz" \
      --artifacts "$run/artifacts" --output-dir "$run/artifacts/evaluation" --holdout-modes "$holdout"
  done
  python scripts/08_summarize.py --runs "$root"
}

teleport_windows() {
  local run
  for seed in "${seeds[@]}"; do
    run="runs_ogb/$teleport/seed_$seed"
    python scripts/ogb/ogb_03_teleport.py --data "$run/data/test.npz" --artifacts "$run/artifacts"
  done
  mkdir -p output
  python - "$teleport" <<'PYTHON'
import json
import sys
from pathlib import Path
from statistics import mean

root = Path("runs_ogb") / sys.argv[1]
reports = [json.loads((root / f"seed_{seed}/artifacts/evaluation/teleport.json").read_text())
           for seed in range(5)]
summary = {}
for method in ("revisit", "etd_novelty", "ast_si_rooms_ind", "resolver_yield_lf"):
    results = [report["methods"][method] for report in reports]
    summary[method] = {
        "auroc_with_teleport": mean(row["auroc_with_teleport"] for row in results),
        "recall_on_stall": mean(row["with_teleport"]["recall_on_stall"] for row in results),
    }
result = json.dumps(summary, indent=2)
Path("output/teleport.json").write_text(result + "\n")
print(result)
PYTHON
}

case "${1:-}" in
  data)
    for seed in "${seeds[@]}"; do
      data="runs/seed_$seed/data"
      python scripts/01_collect.py --split train --episodes 3000 --run-seed "$seed" --output "$data/train.csv"
      python scripts/01_collect.py --split val --episodes 400 --run-seed "$seed" --output "$data/val.csv"
      python scripts/01_collect.py --split test --episodes 600 --run-seed "$seed" --output "$data/test.csv"
      python scripts/02_build_dataset.py --input-dir "$data" --output-dir "$data"
      for dataset in "$ant" "$teleport"; do
        python scripts/ogb/ogb_02_build.py --dataset "$dataset" --run-seed "$seed" \
          --output-dir "runs_ogb/$dataset/seed_$seed/data"
      done
    done
    ;;
  table1|js)
    for testbed in hkr antmaze; do
      for seed in "${seeds[@]}"; do
        python scripts/checks/check_a.py --testbed "$testbed" --seed "$seed" \
          --out "output/statistics/${testbed}_seed$seed.json"
      done
    done
    if [[ $1 == table1 ]]; then
      python scripts/checks/regression_a.py output/statistics output/table1.json
    else
      python scripts/checks/summary_a.py output/statistics output/js.json
    fi
    ;;
  table2)
    evaluate runs oscillate,wander_elim
    evaluate "runs_ogb/$ant" ""
    teleport_windows
    ;;
  window-sweep)
    evaluate runs oscillate,wander_elim
    ;;
  alarms)
    evaluate runs oscillate,wander_elim
    evaluate "runs_ogb/$ant" ""
    teleport_windows
    python scripts/per_behaviour.py --out output/per_behaviour
    ;;
  privileged)
    evaluate "runs_ogb/$ant" ""
    ;;
  figure1)
    python scripts/paper_figures/figure_concept.py
    ;;
  figure2)
    python scripts/paper_figures/figure_pair.py --seed 0
    ;;
  all)
    bash "$0" data
    bash "$0" table1
    python scripts/checks/summary_a.py output/statistics output/js.json
    bash "$0" table2
    python scripts/per_behaviour.py --out output/per_behaviour
    bash "$0" figure1
    bash "$0" figure2
    ;;
  *)
    echo "Usage: bash reproduce.sh {data|table1|js|table2|window-sweep|alarms|privileged|figure1|figure2|all}" >&2
    exit 2
    ;;
esac
