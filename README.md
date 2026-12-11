# Resolver monitor

The resolver detects when an agent's observations stop providing information about an unresolved task answer. A GRU learns to predict the answer from logged prefixes whose answers are later revealed. The monitor sums KL divergence between successive predictions and raises an alarm when the sum stays below a threshold while the prediction is still uncertain. The accompanying paper evaluates the score against exact Bayesian information in a scripted search environment and on recorded maze trajectories.

## 1. Install

Run these commands from this directory with Python 3.10.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install ogbench==1.2.2
```

The first install uses the pinned research packages. The second adds the OGBench downloader. The recorded benchmark input is read directly from the downloaded files.

## 2. Reproduce the results

```bash
bash reproduce.sh all
```

To regenerate one item, prepare the data splits for all five seeds once with `bash reproduce.sh data`, then run the corresponding command below. Figure 1 needs only the installation. The commands use the bundled checkpoints and validation thresholds.

| Item | Command |
| --- | --- |
| Table I | `bash reproduce.sh table1` |
| Section VI-A Jensen–Shannon comparison | `bash reproduce.sh js` |
| Table II | `bash reproduce.sh table2` |
| Window-length sweep | `bash reproduce.sh window-sweep` |
| Section VI-C alarm rates | `bash reproduce.sh alarms` |
| AntMaze privileged-answer comparison | `bash reproduce.sh privileged` |
| Figure 1 | `bash reproduce.sh figure1` |
| Figure 2 | `bash reproduce.sh figure2` |

Look in `output/` for the statistics and behaviour breakdown, `runs*/` for run summaries and teleport scores, and `paper_figures/` for figures. The [manifest](MANIFEST.md) identifies the output fields for each claim. [Verification](VERIFICATION.md) records precision discrepancies and environment limitations.

The original runs used CPU on x86-64 Ubuntu 22.04 with 20 logical CPUs. The source notes estimate about 12 minutes per HiddenKeyRooms seed for the original pipeline including training. Allow several minutes per seed for data preparation and rescoring, plus time for the first OGBench download. The runtime for the complete checkpoint-only workflow is unmeasured.

Resolver, novelty, and progress checkpoints, calibration files and selected result JSON files fit within the repository limits. The failure-prediction checkpoint exceeds the file limit. Its reported score is in `results/runs/summary.json`; the original training entry point in `scripts/03_train.py` can regenerate it. Raw datasets are downloaded or generated locally.
