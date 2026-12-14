# How far can 25 RNA features take a tumour classifier?

A compact classifier assigned **159 of 161 held-out samples** to the right tumour type. Its two errors were both lung adenocarcinomas classified as breast cancer. What happens when the model has never seen the correct answer?

In a separate four-class experiment, a model trained without prostate tumours assigned all 87 prostate samples to the breast class. **59 of those wrong predictions received a score of at least 0.90.** A strong result on familiar tumour types leaves an important failure mode untested.

![Test confusion matrix, withheld tumour failures, panel selection stability and the effect of leaked validation labels](results/overview.svg)

[Explore the confidence threshold](results/explorer.html) · [Study design](METHODS.md) · [Reproduce the analysis](#reproduce-the-analysis) · [Results directory](results/)

Download the HTML file and open it locally to change the withheld class and acceptance threshold. The report works offline. It uses a separate development split to show the cost of rejecting unfamiliar samples on familiar cases.

## What the model learned

The benchmark contains 801 RNA-seq samples with 20,531 anonymised measurements each. Each sample belongs to one of five tumour classes. Only the measured expression matrix and tumour label enter the analysis.

| Tumour class | Development | Calibration | Final test | Correct in test |
|---|---:|---:|---:|---:|
| Breast invasive carcinoma (BRCA) | 192 | 48 | 60 | 60 |
| Colon adenocarcinoma (COAD) | 50 | 12 | 16 | 16 |
| Kidney renal clear cell carcinoma (KIRC) | 93 | 23 | 30 | 30 |
| Lung adenocarcinoma (LUAD) | 90 | 23 | 28 | 26 |
| Prostate adenocarcinoma (PRAD) | 87 | 22 | 27 | 27 |
| **Total** | **512** | **128** | **161** | **159** |

The comparison asks how much performance changes when a compact panel replaces a larger one. The selection procedure used three inner folds to tune feature count and regularisation, repeated inside five outer folds. Each fold ranked features and fitted the scaler from its own training samples. The final choice used all 512 development samples. Calibration and test records stayed outside feature selection.

| Model | Correct | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Majority class | 60 | 37.3% | 20.0% | 0.109 |
| Nearest centroid on 25 features | 158 | 98.1% | 97.9% | 0.984 |
| Logistic regression on 250 features | 160 | 99.4% | 99.3% | 0.995 |
| Selected logistic model on 25 features | 159 | 98.8% | 98.6% | 0.989 |

The 250-feature model classified one more sample correctly. The paired bootstrap interval for the difference in balanced accuracy (compact minus larger) ran from −2.14 to 0.00 percentage points. With very few errors, these intervals are coarse. This comparison does not establish equivalence.

## Four checks beyond accuracy

**Feature stability.** Only 16 of the final 25 features returned in at least 80 of 100 stratified bootstrap samples. Mean pairwise Jaccard overlap between outer-fold panels was 0.448. One outer fold chose 250 features, which also lowers overlap. High classification performance alone gives little assurance about a particular feature list.

**Uncertainty.** The 128 calibration samples set a split-conformal threshold targeting 90% marginal coverage. On the test set, 142 samples received one label and 19 received an empty set. The true label was included for 88.2% overall and 75.0% of the 28 lung cases. The target is marginal under exchangeability. It does not ensure the same observed coverage in each class or under distribution shift.

**Missing classes.** The [withheld-type experiment](results/unseen.csv) removes each class in turn and trains on all other development samples. The model must assign one of the remaining labels. It scored at least 0.90 on 40 of 90 withheld lung samples and 59 of 87 withheld prostate samples. No withheld breast, colon or kidney samples reached that threshold. These are newly fitted 50-feature models, separate from the five-class test.

**Data leakage.** With random labels, a correctly separated workflow averaged 20.2% balanced accuracy across 30 runs. Deliberately using validation labels when selecting features raised this to 35.5%. The [paired demonstration](results/leakage.csv) is isolated from model development and uses only development records.

## Reproduce the analysis

Use Python 3.12 in a fresh environment. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python run.py
python stress.py
python report.py
python -m unittest discover -v
```

The initial run downloads the approximately 70 MB archive, verifies SHA-256 and caches it in data/. The scripts regenerate aggregate tables, the figure and the offline HTML explorer. The test suite runs against synthetic fixtures and committed result tables without a data download. Model fitting is limited to one numerical thread for reproducibility. Last-digit variation may occur across platforms.

| File | Responsibility |
|---|---|
| [dataset.py](panel/dataset.py) | Integrity checks, sample joins and disjoint splits |
| [model.py](panel/model.py) | Feature ranking, training, nested validation and conformal cutoff |
| [run.py](run.py) | Primary evaluation, baselines, bootstrap and summary |
| [challenges.py](panel/challenges.py) | Shuffled labels, panel stability and missing-class tests |
| [stress.py](stress.py) | Leakage demonstration and acceptance curves |
| [report.py](report.py) | Four-panel figure and interactive offline report |
| [tests](tests/) | Numerical checks, failure cases and result reconciliation |

## Scope and attribution

Source: Fiorini, S. (2016). [Gene expression cancer RNA-Seq](https://doi.org/10.24432/C5R88H). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis uses the supplied expression values, subsets samples and features, standardises measurements and reports derived statistics. The source uses placeholder identifiers such as gene_9175. No biological names or pathways are inferred from them.

The split is internal to one benchmark. Donor identity, batch information and independent clinical cohorts are unavailable here. Exact duplicate profiles are checked, but patient overlap and batch confounding cannot be excluded. The model distinguishes tumour categories within this dataset. It has no healthy controls, cannot detect cancer and has no clinical validation.
