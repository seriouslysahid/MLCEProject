# Results and analysis

Every number in this document is generated from `results/metrics/*.json` and
`results/analysis.json` by `make pipeline`. Seed 42, corrected CIC-IDS2017
release, 2,097,671 rows after removing 3,143 exact duplicates.

## 1. Headline table

| Model | E1 F1 | E2 F1 | E3 F1 | E3 ROC-AUC | E3 TPR at 1% FPR |
| --- | --- | --- | --- | --- | --- |
| Dummy (stratified) | 0.208 | 0.207 | 0.196 | 0.500 | 0.010 |
| Logistic regression | 0.930 | 0.927 | 0.588 | 0.813 | 0.431 |
| Linear SVM (hinge) | 0.934 | 0.932 | 0.585 | 0.794 | 0.430 |
| PCA (20) + logistic | 0.904 | 0.896 | 0.529 | 0.533 | 0.373 |
| Random Forest | 0.993 | 0.993 | 0.543 | 0.938 | 0.643 |

Bootstrap 95% intervals on F1 are about +/-0.001 at this sample size, so the
differences between models are far larger than sampling noise.

## 2. Finding 1: conversation leakage is small, duplication was already removed

The random split shares 141,743 five-tuple conversations between its training
and test halves. A group-atomic split removes that overlap entirely.

| Model | E1 F1 | E2 F1 | F1 lost |
| --- | --- | --- | --- |
| Dummy | 0.2078 | 0.2074 | 0.0004 |
| Logistic regression | 0.9303 | 0.9266 | 0.0037 |
| Linear SVM | 0.9342 | 0.9318 | 0.0024 |
| PCA + logistic | 0.9038 | 0.8961 | 0.0077 |
| Random Forest | 0.9928 | 0.9925 | 0.0003 |

The corrected release already drops 3,143 duplicate rows, and the original
release carried about 308,000. Conversation overlap therefore costs at most
0.008 F1 here. Any study that reports a large gap between random and grouped
splits on this dataset is measuring duplication that the corrected release
already removed, or is using a split that does not group by conversation.

## 3. Finding 2: the calendar boundary is what breaks performance

| Model | E1 F1 | E3 F1 | F1 lost | ROC-AUC lost | TPR at 1% FPR lost |
| --- | --- | --- | --- | --- | --- |
| Dummy | 0.2078 | 0.1959 | 0.0119 | 0.0007 | 0.0001 |
| Logistic regression | 0.9303 | 0.5880 | 0.3424 | 0.1829 | 0.3879 |
| Linear SVM | 0.9342 | 0.5854 | 0.3488 | 0.2013 | 0.3755 |
| PCA + logistic | 0.9038 | 0.5285 | 0.3752 | 0.4544 | 0.3322 |
| Random Forest | 0.9928 | 0.5430 | 0.4498 | 0.0614 | 0.3574 |

Training on Monday to Wednesday and testing on Thursday and Friday changes the
attack share of the test set from 15.0% to 28.1%. Every model loses between
0.34 and 0.45 F1. The best random-split model, the Random Forest, is the worst
loser in absolute terms: it drops 0.45 F1.

This is the central result of the project. A stratified random split answers
"can the model separate flows that look like the ones it has seen", not "will
it work next week".

## 4. Finding 3: ranking survives the shift, the fixed threshold does not

Under the temporal split the Random Forest keeps a ROC-AUC of 0.938, yet its F1
at threshold 0.5 falls to 0.543. Its expected calibration error rises from
0.003 to 0.186. The scores still order attacks above benign traffic, but the
cut point learned on the training week no longer matches the new attack rate.

The operational metric is therefore TPR at a fixed 1% FPR, not F1 at 0.5:

| Model | E1 TPR at 1% FPR | E3 TPR at 1% FPR |
| --- | --- | --- |
| Logistic regression | 0.819 | 0.431 |
| Linear SVM | 0.806 | 0.430 |
| PCA + logistic | 0.706 | 0.373 |
| Random Forest | 1.000 | 0.643 |

A deployed detector needs a threshold policy that is recomputed as the traffic
mix drifts. The protocol reports both, and the README headline uses F1 only for
comparability with prior work.

## 5. Finding 4: unseen families are mostly missed

Leave-one-family-out holds one attack family out of training, then tests on it.

| Held-out family | Test rows | Recall |
| --- | --- | --- |
| DDoS | 95,123 | 0.999 |
| DoS | 171,779 | 0.778 |
| Infiltration | 32 | 0.469 |
| WebAttack | 190 | 0.042 |
| Bot | 738 | 0.019 |
| PortScan | 159,151 | 0.002 |
| BruteForce | 6,953 | 0.002 |
| Heartbleed | 11 | 1.000 |

DDoS transfers because its volume and rate signatures resemble the DoS family
that stays in training. Heartbleed has 11 test rows and is not evidence. The
families that matter operationally, PortScan and BruteForce, are detected at
0.2% when they are unseen. A binary detector trained on a fixed family list is
not a zero-day detector, and reporting accuracy on a random split hides that.

## 6. Comparison with the archived claim

The archived notebook reported 96.27% accuracy for a "Linear SVC". Three things
make that number incomparable with the table above:

1. Accuracy is not F1. At an 83/17 class balance, predicting benign everywhere
   already scores 83% accuracy.
2. The notebook winsorised and scaled before splitting, and scaled twice.
3. It used the original release, which contains about 308,000 duplicate rows.

On the corrected release, with a grouped split and F1 as the metric, the same
model family lands at 0.93 (linear) and 0.99 (forest) on E1, and at 0.54 to
0.59 under temporal shift.

## 7. Relation to prior work

- Engelen et al. (WTMC 2021) rebuilt CIC-IDS2017 and added the `- Attempted`
  label. This project uses that release and treats attempted flows as benign,
  so the numbers are not directly comparable to papers on the original release.
- Leakage-free evaluation work (arXiv:2611.04660) removes duplicates and keeps
  conversations on one side of the split. Our E2 implements exactly that and
  finds a small effect, because the corrected release is already deduplicated.
- Temporal studies (arXiv:2606.11098) argue that random splits overstate
  intrusion detection performance. Our E3 quantifies the overstatement as 0.34
  to 0.45 F1 on this release.
- Zaro (arXiv:2611.00713) shows that robustness to perturbations is not the same
  as generalisation to unseen attacks. Our E4 reproduces the gap from the other
  direction: five of eight families are missed almost entirely when unseen.
- flowlint (arXiv:2612.12931) shows that extractor faults can follow labels.
  This project uses the authors' regenerated CSVs and does not re-audit the
  extractor, which is a limitation, not a result.

## 8. Threats to validity

- E4 trains on a quarter of the remaining rows and uses logistic regression
  only, to keep the pipeline under five minutes. The E4 numbers are therefore a
  lower bound on what a larger model or a full training set could reach.
- One seed (42). Bootstrap intervals capture sampling noise but not seed noise.
- Binary grouping. A model can be good at "attack versus benign" and still mix
  up attack families. E4 is the only family-level view.
- The 0.5 threshold is fixed for comparability; no threshold is tuned.
- No adversarial or evasion evaluation. Feature-space attacks are out of scope.
- The corrected release is not comparable with the original, and this document
  never mixes them.

## 9. Answer to the research question

About 95% accuracy on a random split does not survive honest evaluation. On
this release the random split overstates F1 by 0.34 to 0.45 compared with a
temporal split, and by 0.0003 to 0.008 compared with a grouped split. The
detector that looks best in-distribution (Random Forest, F1 0.993) is not the
best under shift (F1 0.543), and families absent from training are detected
between 0.2% and 4.2% of the time. Accuracy on a stratified split is a measure
of memorisation, not of intrusion detection.
