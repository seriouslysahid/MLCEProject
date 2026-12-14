# KPI reference

Every metric this project reports, with its definition, where it is produced
and what the project requires of it. The protocol that freezes these names is
[`PROTOCOL.md`](PROTOCOL.md).

## Data and split integrity

| KPI | Definition | Artifact | Requirement |
| --- | --- | --- | --- |
| Rows ingested | CSV data rows read before cleaning | `results/audit.json` | reported |
| Duplicate rate | exact duplicate rows / rows | `results/audit.json` | reported |
| Missing cells | NaN cells / all cells | `results/audit.json` | reported |
| Infinite cells | cells equal to +/-inf | `results/audit.json` | reported |
| Class balance | attack rows / rows | `results/audit.json` | reported |
| Family support | rows per attack family | `results/audit.json` | reported |
| Group overlap | conversations present on both sides of a split | `results/splits.json` | 0 for E2 |
| Test support | rows per family in the test side | `results/splits.json` | every family > 0 |
| Split fingerprint | SHA256 of the sorted test indices | `results/splits.json` | changes whenever a split changes |

## Detection quality

| KPI | Definition | Artifact | Requirement |
| --- | --- | --- | --- |
| Accuracy | (TP + TN) / N | `results/metrics/*.json` | reported for comparability |
| Precision | TP / (TP + FP) | `results/metrics/*.json` | reported |
| Recall | TP / (TP + FN) | `results/metrics/*.json` | reported |
| F1 | harmonic mean of precision and recall | `results/metrics/*.json` | headline metric |
| MCC | Matthews correlation coefficient | `results/metrics/*.json` | null for single-class folds |
| ROC-AUC | area under the ROC curve | `results/metrics/*.json` | reported |
| PR-AUC | area under the precision-recall curve | `results/metrics/*.json` | reported |
| TPR at 1% FPR | recall when the false positive rate is fixed at 0.01 | `results/metrics/*.json` | operational metric |
| FPR | FP / (FP + TN) at the fixed threshold | `results/metrics/*.json` | reported |
| FNR | FN / (FN + TP) at the fixed threshold | `results/metrics/*.json` | reported |
| FP per 10k | false positives / N x 10000 | `results/metrics/*.json` | analyst workload |
| Per-family recall | TP / support, one value per family | `results/metrics/E4_*.json` | reported |
| F1 interval | 2.5th and 97.5th percentile of a row bootstrap | `results/metrics/*.json` | reported, +/-0.001 on E1 |

## Calibration

| KPI | Definition | Artifact | Requirement |
| --- | --- | --- | --- |
| Brier score | mean squared error between score and outcome | `results/metrics/*.json` | reported for probability models |
| ECE | weighted gap between confidence and observed rate, 10 bins | `results/metrics/*.json` | reported for probability models |

## Delta analysis

| KPI | Definition | Artifact | Requirement |
| --- | --- | --- | --- |
| F1 lost to grouping | F1(E1) - F1(E2) | `results/analysis.json` | reported |
| F1 lost to time | F1(E1) - F1(E3) | `results/analysis.json` | reported |
| AUC lost to time | ROC-AUC(E1) - ROC-AUC(E3) | `results/analysis.json` | reported |
| TPR lost to time | TPR@1%(E1) - TPR@1%(E3) | `results/analysis.json` | reported |

## Engineering

| KPI | Definition | Artifact | Requirement |
| --- | --- | --- | --- |
| Pipeline runtime | wall clock for `make pipeline` from raw CSV | console | under 300 s |
| Style violations | `flake8 --select=WPS,E999,E501` findings | CI | 0, no `noqa` |
| Tests | `pytest` result | CI | all pass |
| Execution order | notebook execution counts increase top to bottom | `scripts/nb.py validate` | must pass |
| Table drift | README block vs regenerated tables | `tests/test_docs_match_results.py` | must match |

## Targets

The project sets process targets, not accuracy promises:

- 0 style violations, 0 `noqa`, all tests passing.
- Group overlap of exactly 0 for E2.
- Every result quoted in `README.md` or `docs/RESULTS.md` must be reproducible
  from `results/` by the documentation test.
- No claim is made unless it has a confidence interval or a stated sample size.
