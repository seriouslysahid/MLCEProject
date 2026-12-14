# Limitations

What this project does not cover, and why. Each item names the artefact that
would change if it were addressed.

## Data

- **One week of traffic.** CIC-IDS2017 covers five days in July 2017. The
  temporal split trains on three days and tests on two. A real deployment sees
  weeks and months, so E3 is a lower bound on drift, not an estimate of it.
- **Label noise remains.** The corrected release fixes the known labelling and
  flow-construction faults of Engelen et al. (2021), but no ground truth for a
  network capture is perfect. `results/audit.json` records the raw counts so a
  future re-label can be compared.
- **Extractor faults are not re-audited.** flowlint (arXiv:2612.12931) shows
  extractor bugs can follow labels. This project uses the authors' regenerated
  CSVs and trusts them. It does not run an independent extractor audit.
- **Corrected release only.** Numbers here are not comparable with papers that
  used the original Kaggle snapshot. This repository never mixes the two.

## Protocol

- **Binary grouping.** The headline task is attack versus benign. A model can
  score well here and still mix up attack families. E4 is the only family-level
  view.
- **One seed (42).** Bootstrap intervals cover sampling noise, not seed noise.
  `scripts/run_pipeline.py` accepts other seeds only through code changes, so
  seed spread is not measured.
- **Fixed threshold.** Metrics use 0.5 for probability models and 0 (the
  decision boundary) for the hinge model. No threshold tuning is performed, and
  TPR at 1% FPR is reported separately to describe the operational point.
- **E4 is a reduced study.** Leave-one-family-out trains on a quarter of the
  remaining rows with logistic regression only, to keep the pipeline under five
  minutes. The E4 numbers are a lower bound on what a larger model or the full
  training set could reach.
- **Rows, not conversations, in the bootstrap.** The interval resamples rows,
  so it understates variance when flows are correlated within a conversation.

## Models

- **No deep learning.** Transformers, CNNs and graph models are out of scope.
  The literature cited in `docs/RESULTS.md` reports that they need genuine
  sequence inputs and leakage-free splits to show gains, which this project does
  not provide.
- **No adversarial evaluation.** Feature-space evasion, poisoning and
  perturbation attacks are not tested. Zaro (arXiv:2611.00713) shows robustness
  to perturbation is not the same as generalisation to unseen attacks, and this
  project only measures the latter.
- **No cost-sensitive deployment layer.** A real NIDS trades false positives
  against analyst time. The project reports FP per 10k but does not optimise a
  cost function.

## Engineering

- **Single host, single process.** No distributed or stream processing. The
  pipeline fits in memory because the corrected release is 1.1 GB; a production
  capture would not.
- **No model persistence.** Nothing is serialised for serving. `results/`
  contains metrics and predictions, not a deployable artefact.
- **Windows and macOS are untested.** The pipeline assumes a POSIX shell and
  `make`.
