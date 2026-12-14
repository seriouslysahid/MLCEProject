# Archive

`legacy_notebook_2025.ipynb` is the original course submission, kept unchanged
for provenance. It is not part of the build or the style gates.

Known defects, recorded so the rewrite can be compared against them:

- README and slides report 96.27 / 90.99 / 90.21 accuracy; the notebook output
  shows 95.65 / 89.86 / 85.98.
- The notebook reports a "Linear SVC" but trains `SGDClassifier`.
- Winsorisation bounds are computed before the train/test split.
- Features are scaled twice: saved as scaled Feather files, then rescaled.
- Cross-validation ends in `KeyboardInterrupt`; the following cell still plots a
  stale `cv_df`.
- A Kaggle API key is hardcoded in the setup cell.

`legacy_explanation.md` and `legacy_presentation.md` describe the same submission.
They are archived because their numbers and cell references do not match the
notebook they claim to explain.

The hardcoded Kaggle key in the archived notebook has been replaced with
`REDACTED_SEE_GIT_HISTORY`. History was not rewritten; the key must be revoked
in the Kaggle account.
