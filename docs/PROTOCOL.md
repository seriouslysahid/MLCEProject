# Evaluation protocol (frozen v1)

This file is frozen before modelling. Any change is a new version with a
decision-log entry, so results can always be traced to a protocol.

## 1. Research question

Does the widely reported ~95% accuracy of a per-flow CIC-IDS2017 classifier
survive evaluation that removes duplicate leakage, respects temporal order,
and withholds whole attack families from training?

## 2. Dataset

CIC-IDS2017, eight CSV files, 2,830,743 raw flows, 78 numeric features.

Decision D2 (accepted): the project uses the corrected release of Engelen,
Rimmer and Joosen (WTMC 2021), available at
`https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip`.

| Fact | Value |
| --- | --- |
| Files | 5 daily CSVs, Monday to Friday |
| Rows | 2,100,814 |
| Columns | 84, including five-tuple, timestamp and label |
| Raw labels | 25, including `X - Attempted` variants |
| Exact duplicates | 3,143 (0.15%) |
| Missing cells | 1,610 |
| Infinite values | 0 |
| Timestamp range | 2017-07-03 to 2017-07-07 |

Every input file is hashed into `data/MANIFEST.sha256`. Attempted flows are
relabelled BENIGN, following the authors' own evaluation. Results from the
original Kaggle snapshot and from this release are never mixed.

## 3. Splits

| ID | Split | Rule | What it measures |
| --- | --- | --- | --- |
| E1 | Random stratified 70/30 | `train_test_split(stratify=y, seed=42)` | Baseline; comparable to the original project and most papers. |
| E2 | Group-atomic 70/30 | One conversation key (five-tuple) never crosses the cut | How much performance came from near-duplicate flows. |
| E3 | Temporal | Monday to Wednesday train, Thursday to Friday test | Forward-in-time generalisation. |
| E4 | Leave-one-family-out | One attack family absent from training, then tested on it | Unseen-attack generalisation. |

Families for E4: DoS/DDoS, PortScan, BruteForce, WebAttack, Bot, Infiltration,
Heartbleed. Benign traffic is present in every training fold.

## 4. Models

| ID | Model | Notes |
| --- | --- | --- |
| M0 | Dummy (stratified) | Floor. Any model must beat it. |
| M1 | Logistic Regression | Scaled, balanced class weights. |
| M2 | SGDClassifier, hinge loss | Linear SVM approximation that scales to 2.5M rows. |
| M3 | PCA (20 components) + Logistic Regression | Dimensionality reduction baseline. |
| M4 | Random Forest (200 trees) | Non-linear reference model. |

All preprocessing is fitted inside a scikit-learn `Pipeline` on training rows
only. Imputation, winsorisation bounds and scaling never see test rows.

## 5. Frozen KPI list

| Group | KPI | Definition | Role |
| --- | --- | --- | --- |
| Data | rows ingested | raw flow count | provenance |
| Data | duplicate rate | exact duplicates / rows | leakage risk |
| Data | NaN rate, inf rate | cells / all cells | cleaning load |
| Data | class balance | attack share | imbalance check |
| Data | family counts | flows per family | coverage check |
| Split | group overlap | shared conversation keys across the cut | must be 0 for E2 |
| Split | test support per family | rows per family in test | significance |
| Split | split fingerprint | SHA256 of index arrays | reproducibility |
| Quality | accuracy | (TP+TN) / N | comparability only |
| Quality | balanced accuracy | mean of per-class recall | imbalance-aware |
| Quality | precision | TP / (TP+FP) | false alarm cost |
| Quality | recall | TP / (TP+FN) | missed attack cost |
| Quality | F1 (attack class) | harmonic mean | headline metric |
| Quality | MCC | correlation of labels and predictions | single balanced score |
| Quality | ROC-AUC | rank quality | threshold-free |
| Quality | PR-AUC | area under precision-recall | imbalanced ranking |
| Quality | TPR at 1% FPR | recall when FPR is fixed at 1% | operational point |
| Quality | FPR, FNR | error rates at the chosen threshold | deployment risk |
| Quality | false positives per 10k | FP / N x 10000 | analyst workload |
| Per family | recall per family | TP / support per family | worst-case detection |
| Stability | CV F1 mean and std | 5-fold stratified CV | variance |
| Stability | bootstrap 95% CI | 1000 group resamples | uncertainty |
| Calibration | Brier score | mean squared probability error | probability quality |
| Calibration | ECE (10 bins) | weighted calibration error | reliability |
| Cost | train seconds | wall clock | retraining feasibility |
| Cost | inference ms per 1k rows | wall clock | throughput |
| Cost | model size KB | serialised size | deployment |
| Cost | peak RAM MB | `tracemalloc` peak | hardware floor |
| Honesty | delta F1 E1-E2 | optimism from duplicates | contribution |
| Honesty | delta F1 E1-E3 | optimism from temporal mixing | contribution |
| Honesty | delta F1 E1-E4 | optimism about unseen attacks | contribution |

## 6. Decision rules

1. Headline metrics are F1 on the attack class and TPR at 1% FPR. Accuracy is
   reported only for comparison with prior work.
2. The operating threshold is chosen on validation rows at 1% FPR. Test rows
   never choose a threshold.
3. A model is better only when the bootstrap 95% CI of the difference excludes
   zero.
4. No number appears in the README before it exists in `results/*.json`. A test
   enforces this.

## 7. Reproducibility rules

- Seeds: 42 primary, 2 and 123 for spread.
- Every run writes a JSON record with seeds, versions, dataset hashes, split
  fingerprint and prediction hash.
- `NIDS_SAMPLE_ROWS=200000` runs the same code on a sample for CI and for the
  notebook smoke test. Sample runs are marked as such in results.

## 8. Decision log

| ID | Decision | Status |
| --- | --- | --- |
| D1 | Logic lives in `src/nids`, notebook stays thin | accepted: WPS202 limits a notebook to 7 module members |
| D2 | Dataset release: corrected WTMC 2021 labels | accepted |
| D3 | Add RandomForest as a non-linear baseline | accepted |
| D4 | Fast-mode sample size 200000 rows | accepted |
| D5 | Keep git history that contains the old Kaggle key | accepted; working copy redacted, key rotated outside the repo |

## 9. References

1. Sharafaldin, Lashkari, Ghorbani. Toward Generating a New Intrusion Detection
   Dataset and Intrusion Traffic Characterization. ICISSP 2018.
   doi:10.5220/0006639801080116
2. Engelen, Rimmer, Joosen. Troubleshooting an Intrusion Detection Dataset:
   the CICIDS2017 Case Study. IEEE SPW 2021. doi:10.1109/SPW53761.2021.00009
3. flowlint: Auditing network intrusion detection datasets from the feature
   table alone. arXiv:2612.12931
4. Leakage-free evaluation of residual graph convolutional networks for
   network intrusion detection. arXiv:2611.04660
5. Do Transformers Actually Help Intrusion Detection? arXiv:2606.11098
6. Adversarial Robustness Is Not Zero-Day Generalization. arXiv:2611.00713
