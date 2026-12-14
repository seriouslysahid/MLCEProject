# Presentation: leakage-aware intrusion detection

Ten minutes, eleven slides. Numbers are rounded; exact values and confidence
intervals are in [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Slide 1 — Title

**Leakage-Aware Intrusion Detection on CIC-IDS2017**

Does the reported 95% accuracy survive an honest split?

> Speaker notes: "Every NIDS paper reports high accuracy on a random split.
> This project asks a narrower question: how much of that number is the model,
> and how much is the split?"

---

## Slide 2 — The problem

- A stratified random split shares flows between training and test.
- CIC-IDS2017 also has a known duplicate problem.
- Deployment is not random: traffic arrives in time, and attacks change.

**Question:** how much accuracy is left when the split stops flattering the model?

> Speaker notes: "We are not trying to beat a benchmark. We are trying to find
> out which part of the benchmark is real."

---

## Slide 3 — Data

- Corrected CIC-IDS2017 release (Engelen, Rimmer, Joosen, WTMC 2021).
- 5 daily CSV files, 84 columns, five-tuple and timestamp included.
- 2,100,814 raw flows; 3,143 exact duplicates removed; 2,097,671 modelled.
- 25 raw labels collapse to benign plus 8 attack families.
- `Attempted` flows count as benign, following the authors' evaluation.

> Speaker notes: "We use the corrected release because the original contains
> flow-construction and labelling faults. The audit is in
> `results/audit.json`."

---

## Slide 4 — Protocol

| Split | Rule | Question |
| --- | --- | --- |
| E1 | random stratified 70/30 | baseline |
| E2 | whole conversations on one side | leakage from repeats |
| E3 | Mon–Wed train, Thu–Fri test | forward in time |
| E4 | hold one family out | unseen attacks |

Models: dummy, logistic regression, linear SVM, PCA + logistic, random forest.
Preprocessing is fitted inside a scikit-learn pipeline on training rows only.

> Speaker notes: "Four splits, five models, one frozen metric list. Nothing is
> tuned on the test set."

---

## Slide 5 — Results

| Model | E1 F1 | E2 F1 | E3 F1 |
| --- | --- | --- | --- |
| Logistic regression | 0.930 | 0.927 | 0.588 |
| Linear SVM | 0.934 | 0.932 | 0.585 |
| PCA + logistic | 0.904 | 0.896 | 0.529 |
| Random forest | 0.993 | 0.993 | 0.543 |

> Speaker notes: "Read the columns, not the rows. The interesting number is the
> third one."

---

## Slide 6 — Finding 1: repeats are already handled

- E1 shares 141,743 conversations between train and test.
- Removing them (E2) costs at most 0.008 F1.
- The corrected release already removed the duplicate rows that used to drive
  this gap.

> Speaker notes: "A group split matters, but on this release it is not where the
> optimism lives. That is a result, not a failure to find one."

---

## Slide 7 — Finding 2: the calendar is the cliff

- Training on three days and testing on two costs 0.34 to 0.45 F1.
- ROC-AUC drops too, and TPR at 1% FPR drops by about 0.33 to 0.39.
- The attack share changes from 15.0% to 28.1% across the cut.

> Speaker notes: "This is the main result. A random split answers the wrong
> question for a system that will run next week."

---

## Slide 8 — Finding 3: ranking survives, the cut point does not

- The forest keeps E3 ROC-AUC 0.938 but falls to F1 0.543 at threshold 0.5.
- Its calibration error rises from 0.003 to 0.186.
- The scores still order attacks above benign flows; the decision threshold is
  what stopped matching the traffic.

> Speaker notes: "This is why we report TPR at 1% FPR next to F1. It is the
> number that survives the shift."

---

## Slide 9 — Finding 4: unseen families are missed

Recall when a family is held out of training:

| Family | Recall |
| --- | --- |
| DDoS | 0.999 |
| DoS | 0.778 |
| Infiltration | 0.469 |
| WebAttack | 0.042 |
| Bot | 0.019 |
| PortScan | 0.002 |
| BruteForce | 0.002 |

> Speaker notes: "DDoS transfers because it looks like the DoS family that
> stayed in training. Port scans and brute force do not transfer at all. A
> binary detector is not a zero-day detector."

---

## Slide 10 — How it is built

- One command rebuilds everything: `make pipeline`, under five minutes.
- 0 style violations from wemake-python-styleguide, no `noqa`.
- 40 unit tests, including tests that fail if the README drifts from results.
- The report notebook is executed top to bottom and validated on execution
  order.

> Speaker notes: "The engineering matters because the numbers have to be
> reproducible. If someone cannot rerun it, the result is a screenshot."

---

## Slide 11 — Limits and next steps

- One week of traffic, one seed, fixed threshold, no deep models.
- E4 is a reduced study: quarter training set, logistic model only.
- Next: seed spread, threshold policy tuned per period, extractor audit,
  multicast family grouping.

> Speaker notes: "We are explicit about what we did not do. The honest version
> of the result is smaller than 95%, and that is the point."
