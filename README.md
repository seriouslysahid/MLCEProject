# Leakage-Aware Intrusion Detection on CIC-IDS2017

[![ci](https://github.com/seriouslysahid/MLCEProject/actions/workflows/ci.yml/badge.svg)](https://github.com/seriouslysahid/MLCEProject/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![style](https://img.shields.io/badge/style-wemake--python--styleguide-000000.svg)](https://github.com/wemake-services/wemake-python-styleguide)
[![status](https://img.shields.io/badge/status-results%20complete-brightgreen.svg)](#results)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A machine learning study of network intrusion detection on CIC-IDS2017.

**Research question.** Per-flow classifiers report about 95% accuracy on
CIC-IDS2017. How much of that survives evaluation that removes duplicate
leakage, respects the order of the capture days, and withholds whole attack
families from training?

This repository is a rebuild of a third-year course project. The original
notebook is preserved in `archive/` with its defects listed; it is not used and
not trusted.

---

## Status

| Phase | Scope | State |
| --- | --- | --- |
| S1 | Repository, tooling, notebook editor, style gates | done |
| S2 | Corrected dataset, hashing, audit | done |
| S3 | Cleaning and leakage-safe splits | done |
| S4 | Models | done |
| S5 | Evaluation and KPIs | done |
| S6 | Generalisation study | done |
| S7 | Report notebook | done |
| S8 | Documentation | done |
| S9 | Verification and release | next |

## Dataset

Corrected CIC-IDS2017 release of Engelen, Rimmer and Joosen (WTMC 2021), which
fixes flow construction, feature extraction and ground-truth labels.

| Fact | Value |
| --- | --- |
| Files | 5 daily CSVs |
| Rows | 2,100,814 |
| Columns | 84, with five-tuple, timestamp and label |
| Raw labels | 25, including `X - Attempted` |
| Exact duplicates | 3,143 (0.15%) |
| Missing cells | 1,610 |
| Infinite values | 984 |
| Timestamp range | 2017-07-03 to 2017-07-07 |

Attempted flows are treated as benign, following the authors' evaluation.
Every input file is hashed in `data/MANIFEST.sha256`. See `data/README.md` for
acquisition and `results/audit.json` for the generated audit.

## Protocol

Four splits, four models, one frozen metric list. Full detail and the decision
log live in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

| Split | Rule | Question |
| --- | --- | --- |
| E1 | Random stratified 70/30 | Baseline, comparable with prior work |
| E2 | Group-atomic by five-tuple | How much came from near-duplicate flows? |
| E3 | Monday-Wednesday train, Thursday-Friday test | Does it hold forward in time? |
| E4 | Leave-one-family-out | Does it detect families never seen in training? |

Models: Dummy, Logistic Regression, SGD hinge classifier, PCA + Logistic
Regression, Random Forest.

Headline metrics are F1 on the attack class and TPR at 1% FPR. Accuracy is
reported only for comparability. A model wins only when the bootstrap 95%
confidence interval of the difference excludes zero.

### Split integrity

Generated from `results/splits.json` by `scripts/build_splits.py`. Rows are
2,097,671 after dropping 3,143 exact duplicates.

| Split | Train rows | Test rows | Attack rate train / test | Shared conversations |
| --- | --- | --- | --- | --- |
| E1 | 1,468,369 | 629,302 | 20.7% / 20.7% | 141,743 |
| E2 | 1,470,028 | 627,643 | 20.7% / 20.7% | 0 |
| E3 | 1,190,531 | 907,140 | 15.0% / 28.1% | 115,238 |

E1 shares 141,743 conversations across the cut. That is the optimism E2 removes,
and it is far larger than the 3,143 duplicate rows would suggest. E3 cannot make
conversations disjoint without breaking the calendar, so it measures
forward-in-time behaviour instead, and its attack rate shifts from 15.0% to
28.1% between the two halves of the week.

## Results

Seed 42, corrected release, 2,097,671 rows after deduplication. The two tables
below are generated from `results/metrics/*.json` by `make tables`; edit the
pipeline, not the table. Full analysis: [`docs/RESULTS.md`](docs/RESULTS.md).

<!-- BEGIN RESULTS -->
### Same-week performance

| Model | E1 F1 | E2 F1 | E3 F1 |
| --- | --- | --- | --- |
| dummy | 0.208 | 0.207 | 0.196 |
| logistic | 0.930 | 0.927 | 0.588 |
| sgd | 0.934 | 0.932 | 0.585 |
| pca_logistic | 0.904 | 0.896 | 0.529 |
| forest | 0.993 | 0.993 | 0.543 |

### Unseen attack families (E4)

| Held-out family | Test rows | Recall |
| --- | --- | --- |
| BruteForce | 6,953 | 0.002 |
| PortScan | 159,151 | 0.002 |
| Bot | 738 | 0.019 |
| WebAttack | 190 | 0.042 |
| Infiltration | 32 | 0.469 |
| DoS | 171,779 | 0.778 |
| DDoS | 95,123 | 0.999 |
| Heartbleed | 11 | 1.000 |
<!-- END RESULTS -->

Calibration on E1: Brier 0.002 and ECE 0.003 for the forest, Brier 0.022 and
ECE 0.023 for logistic regression. Bootstrap 95% intervals on F1 are about
+/-0.001 at this sample size, so the gaps between models are not sampling noise.

### Findings

1. **Conversation leakage is small on this release.** E1 to E2 costs about
   0.004 F1 for every model, even though 141,743 conversations cross the E1
   cut. Row duplication was never the main source of optimism here.
2. **Temporal shift is what breaks the models.** E1 to E3 costs 0.34 to 0.45
   F1. PCA + logistic collapses to a ROC-AUC of 0.533, which is chance.
3. **Ranking survives better than the fixed threshold.** Under shift the forest
   keeps a ROC-AUC of 0.938 but falls to 0.543 F1 at threshold 0.5, and its ECE
   rises to 0.186. The scores still order attacks well; the default cut point
   no longer matches the new attack rate.
4. **The strongest model in-distribution is not the strongest under shift.**
   The forest wins E1 and E2 and loses to both linear models on E3 F1.

Families that resemble known traffic (DDoS, DoS) transfer. Port scans, brute
force attempts, bots and web attacks are almost never flagged when absent from
training. A single binary detector trained on a fixed set of families does not
generalise to new ones.

The archived notebook claimed 96.27% accuracy for a "Linear SVC" that was in
fact an `SGDClassifier`, with preprocessing leakage and a crashed
cross-validation. That claim is the hypothesis under test, not a result.

## Reproduce

```bash
make setup      # Python 3.12 environment, pinned dependencies
# place the corrected CSVs in data/cicids2017 (see data/README.md)
make pipeline   # audit, splits, 23 model runs, metrics and figures
make check      # style gates and tests
```

## Documentation

| Document | Content |
| --- | --- |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | Frozen protocol: splits, models, KPI list, decision log |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Results, four findings, prior-work comparison, validity threats |
| [`docs/KPIS.md`](docs/KPIS.md) | Every KPI with its definition, artefact and requirement |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | What the project does not cover and why |
| [`PRESENTATION.md`](PRESENTATION.md) | Eleven-slide deck with speaker notes |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Setup, rules and the cell-addressed notebook workflow |
| [`CITATION.cff`](CITATION.cff) | Citation metadata |

## Repository map

```
src/nids/        pipeline package (config, data, labels, audit, manifest)
scripts/nb.py    cell-addressed notebook editor, no whole-file rewrites
scripts/         data audit and report tooling
notebooks/       nids_report.ipynb, the deliverable
tests/           unit tests for labels, audit, manifest and the editor
docs/PROTOCOL.md frozen protocol, KPI list, decision log
data/            acquisition notes and SHA256 manifest (CSVs not committed)
results/         generated JSON and tables
figures/         generated figures
archive/         original course submission, unchanged except a redacted key
```

## Engineering standards

- `flake8 --select=WPS,E999,E501` reports nothing on `src`, `scripts`, `tests`.
- Cold end-to-end pipeline: 181 s idle, 280 s under load, for 2.1M rows, 23 fits and the full analysis.
- `nbqa flake8` reports nothing on `notebooks`.
- 43 unit tests, run in CI on every push.
- The report notebook is executed top to bottom by `make notebook`, and
  `scripts/nb.py validate` fails if execution counts are not increasing.
- Notebooks are edited by cell through `scripts/nb.py`, so a one-cell change
  produces a one-cell diff. Running the same edit twice produces zero diff.
- Input files are hashed in `data/MANIFEST.sha256`. Run manifests with seeds,
  package versions and split fingerprints arrive with the training pipeline.

## Known limitations

- Single-host evaluation; no distributed preprocessing.
- Binary attack detection plus a family-level study, not 25-class prediction.
- Calibration is measured, not optimised.
- The corrected release changes the class distribution, so numbers are not
  directly comparable to papers that used the original snapshot.

## References

1. Sharafaldin, Lashkari, Ghorbani. *Toward Generating a New Intrusion Detection
   Dataset and Intrusion Traffic Characterization.* ICISSP 2018.
   doi:10.5220/0006639801080116
2. Engelen, Rimmer, Joosen. *Troubleshooting an Intrusion Detection Dataset: the
   CICIDS2017 Case Study.* IEEE SPW 2021. doi:10.1109/SPW53761.2021.00009
3. Pietikäinen. *flowlint: Auditing network intrusion detection datasets from the
   feature table alone.* arXiv:2612.12931
4. Iqbal. *Leakage-free evaluation of residual graph convolutional networks for
   network intrusion detection.* arXiv:2611.04660
5. Moczkodan, Ragab. *Do Transformers Actually Help Intrusion Detection?*
   arXiv:2606.11098
6. Zaro. *Adversarial Robustness Is Not Zero-Day Generalization.*
   arXiv:2611.00713

## Contact

Course project, maintained by the repository owner. Issues and pull requests are
welcome; please run `make check` before submitting.
