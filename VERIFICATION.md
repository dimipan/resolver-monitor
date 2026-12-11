# Verification

Verification used the original five seeds, frozen checkpoints, thresholds and archived arrays in a temporary working copy. It did not retrain any model. The episode smoke test used existing seed 0.

## Environment and smoke test

A fresh Python 3.10 virtual environment was created in a temporary directory. The attempted `pip install -r requirements.txt` failed at `gymnasium==1.4.0` with “No matching distribution found.” The fallback used the fresh interpreter with the existing research environment's package directory on its import path. Every package listed in `requirements.txt` matched the pinned version at runtime. This verifies execution with the research packages but leaves a clean install from the index and the OGBench package download unverified. OGBench evaluation used the archived generated split arrays.

Imports, a 12-step HiddenKeyRooms episode, exact split construction, a GRU forward pass and a finite KL window score passed. Both figure scripts generated PDFs. Figure 1 reproduced the displayed belief-change values. Figure 2 reproduced the archived episode selections exactly. Rendering differed in spacing from the submitted PDF.

## Table I

Five-seed means and sample standard deviations compare as follows. Each cell shows regenerated values at the submitted precision. Bold cells differ from the accompanying paper.

| Statistic | HKR learned fidelity | HKR exact fidelity | HKR learned contradicting FA | HKR exact contradicting FA | AntMaze learned fidelity |
| --- | ---: | ---: | ---: | ---: | ---: |
| KL | 0.83 ± 0.02 | 0.99 | 1 ± 2% | 0% | 0.78 |
| Entropy reduction | 0.77 ± 0.01 | 0.93 | 49 ± 8% | 85% | **0.71** |
| Log gain | 0.60 ± 0.02 | 0.91 | 80 ± 6% | 97% | 0.47 |

- AntMaze learned entropy-reduction fidelity was **0.71481373**, which rounds to **0.71**. The accompanying paper reports **0.72**.
- The original HiddenKeyRooms exact-KL evaluator uses the stored step KL. Rescoring that quantity gives **0.9887**, which rounds to the reported **0.99**. The separately labelled check that recomputes KL from stored beliefs gives **0.98180714**, which rounds to **0.98**.
- The original comparison script applies a tolerance wider than the reported precision and reports the check as passing. The discrepancies above were recorded without further investigation or changes to numerical logic.

## Table II

All 20 AUROCs regenerated to the reported three decimal places.

| Monitor | HKR all | HKR repeated | HKR novel | AntMaze all | Teleport windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Revisit | 0.724 | 0.722 | 0.493 | 0.869 | 0.688 |
| ETD-style novelty | 0.837 | 0.826 | 0.877 | 0.911 | 0.639 |
| AST, rooms | 0.905 | 0.863 | 0.936 | 0.919 | 0.707 |
| Resolver, stall-label-free | 0.959 | 0.952 | 0.963 | 0.962 | 0.969 |

## Other outputs from the same frozen evaluation

- Jensen–Shannon and KL AUROCs round to 0.964 and 0.960. Mean absolute errors round to 0.33 and 0.25 bits per window.
- At 8/12/16/20 steps, the resolver AUROCs are 0.964/0.959/0.953/0.945 and the original milestone AST sweep gives 0.894/0.902/0.911/0.915. The Table II AST uses the room-based rules.
- HiddenKeyRooms alarm rates, including the silent vs reading-stall breakdown, and the AntMaze settled false-alarm rates agree at the displayed precision.
- Mean teleport recall was **49.499956%**, which rounds directly to **49%**. The accompanying paper reports **50%**. This precision discrepancy was recorded without further investigation.
- AntMaze answer cross-entropy rounds to 0.975/0.887 nats and ungated AUROC to 0.962/0.971.
- The cycle and progress checkpoints or scores are reproducible with the supplied files. The frozen failure-prediction estimator exceeds the artifact limit. Its stored AUROC is 0.567 in the archived summary, and it was not refit or rescored.
