# Leakage-Aware Intrusion Detection on CIC-IDS2017

[![ci](https://github.com/seriouslysahid/MLCEProject/actions/workflows/ci.yml/badge.svg)](https://github.com/seriouslysahid/MLCEProject/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![style](https://img.shields.io/badge/style-wemake--python--styleguide-000000.svg)](https://github.com/wemake-services/wemake-python-styleguide)
[![status](https://img.shields.io/badge/status-results%20pending-orange.svg)](#results)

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
| S4 | Models | next |
| S5 | Evaluation and KPIs | pending |
| S6 | Generalisation study | pending |
| S7 | Report notebook | pending |
| S8 | Documentation | pending |
| S9 | Verification and release | pending |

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
| Infinite values | 0 |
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
| E2 | 1,471,702 | 625,969 | 20.7% / 20.6% | 0 |
| E3 | 1,190,531 | 907,140 | 15.0% / 28.1% | 115,238 |

E1 shares 141,743 conversations across the cut. That is the optimism E2 removes,
and it is far larger than the 3,143 duplicate rows would suggest. E3 cannot make
conversations disjoint without breaking the calendar, so it measures
forward-in-time behaviour instead, and its attack rate shifts from 15.0% to
28.1% between the two halves of the week.

## Results

Pending. Every table in this README will be generated from `results/*.json` by
`scripts/render_tables.py`, and a test will fail if a hand-edited number drifts
from the stored results. No result is claimed before it is measured.

The archived notebook claimed 96.27% accuracy for a "Linear SVC" that was in
fact an `SGDClassifier`, with preprocessing leakage and a crashed
cross-validation. That claim is the hypothesis under test, not a result.

## Reproduce

```bash
make setup      # Python 3.12 environment, pinned dependencies
# place the corrected CSVs in data/cicids2017 (see data/README.md)
make audit      # hash inputs, write results/audit.json
make splits     # build E1-E4 and write results/splits.json
make check      # style gates and tests
```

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
- `nbqa flake8` reports nothing on `notebooks`.
- 17 unit tests, run in CI on every push.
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
