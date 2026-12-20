# Multi-topic social spam detection

**[Journal of Information Science · 2024](https://doi.org/10.1177/01655515221124062)** · [Feature matrix](dataset-numerical.csv) · [Feature statistics](feature-summary.csv) · [Split example](#create-a-stratified-holdout) · [Cite this work](#citation)

Which activity patterns help distinguish social spam from other microblogging behaviour? The study examines topic-specific and account-level features. This repository provides **3,995 distinct numerical feature vectors**, each with 18 predictors and one binary label.

![In the original file, an unshuffled 20% holdout contains only label 1. A stratified holdout contains 497 rows of label 0 and 302 of label 1.](overview.svg)

## Read the matrix

[dataset-numerical.csv](dataset-numerical.csv) has a header and a UTF-8 byte order mark. Every field is populated. The [feature summary](feature-summary.csv) reports the minimum, median, maximum, number of distinct values and zero count for each predictor.

| Fields | Contents | Handling |
| --- | --- | --- |
| `x1` through `x10` | Ten integer-valued predictors | Retain zero values |
| `x11` and `x12` | Fractional values, including negatives in `x12` | Use signed floating point |
| `x13` through `x18` | Six integer-valued predictors | Keep the recorded scale until splitting |
| `label` | Binary response | Exclude from the predictors |

The article describes features derived from content, account characteristics, interactions and topics. The released matrix uses positional names. Retain these names in feature importance reports unless you have a verified field-to-feature mapping.

## Check the row order

| Label | Rows | Share | Data rows, excluding the header |
| --- | ---: | ---: | --- |
| `0` | 2,487 | 62.25% | 1–2,487 |
| `1` | 1,508 | 37.75% | 2,488–3,995 |

**The file is sorted by label.** A sequential split at 80% would leave the test set with 799 observations of label `1` and none of label `0`. Keep row numbers out of the feature set. State which code you treat as positive when reporting class-specific results.

## Create a stratified holdout

This is an example for a new analysis. The matrix does not include the original fold assignments. Install `pandas` and `scikit-learn`, then run the following from the repository root.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("dataset-numerical.csv", encoding="utf-8-sig")
features = [f"x{i}" for i in range(1, 19)]
assert data.columns.tolist() == features + ["label"]
assert data["label"].value_counts().to_dict() == {0: 2487, 1: 1508}
assert data[features].notna().all().all()

X_train, X_test, y_train, y_test = train_test_split(
    data[features], data["label"], test_size=0.20,
    random_state=42, stratify=data["label"]
)
print(X_train.shape, X_test.shape)
print(y_test.value_counts().sort_index().to_dict())
```

The example yields 3,196 training observations and 799 test observations. Fit any preprocessing, feature selection or resampling within the training folds.

## Report the comparison

Always predicting the majority code gives 62.25% accuracy on the full matrix. Report per-class precision, recall and F1 alongside macro F1 and a confusion matrix to show how performance differs by class.

The release contains no account IDs, raw posts or collection scripts. Evaluations that require grouping observations by account or reconstructing timelines need additional metadata.

## Citation

Bilal Abu-Salih, Dana Al Qudah, Malak Al-Hassan, Seyed Mohssen Ghafari, Tomayess Issa, Ibrahim Aljarah, Amin Beheshti, Sulaiman Alqahtani (2024). [An intelligent system for multi-topic social spam detection in microblogging](https://doi.org/10.1177/01655515221124062). *Journal of Information Science*, **50**(6), 1471–1498.

[BibTeX](paper.bib) · [Citation metadata](CITATION.cff) · [Earlier preprint](https://arxiv.org/abs/2201.05203)

Record the commit used in your analysis. The figures and counts here refer to [`af72df0e`](https://github.com/b-abusalih/SocialSpamDetection/tree/af72df0e16c1d2b21c6f2c829b676dc3c340d2d3). [SHA256SUMS](SHA256SUMS) lists the checksums of the original research files.
