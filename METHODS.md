# Study design and audit trail

## 1. What can be learned from 801 rows?

The expression matrix has more than 25 columns for every sample. Even random labels can look predictable when thousands of columns compete to match them. The central design rule is that any step using labels, including selecting a gene list, belongs inside the training split.

The loader checks the archive digest and reads only the named data and label files. It rejects missing or mismatched IDs, duplicate profiles and non-finite values. Labels are aligned by sample identifier. The input consists of processed expression measurements, so this workflow does not apply a raw-count normalisation or claim to assess sequencing quality.

## 2. Follow one model fit

1. Split by class with seed 42 to reserve 161 records. Split the remainder with seed 43 to obtain 512 development and 128 calibration samples.
2. Within each training fold, rank nonconstant columns by between-class sum of squares divided by within-class sum of squares. The degrees-of-freedom factor is common to all genes, so this has the one-way ANOVA F ranking. A unit test compares the order with SciPy. This is a ranking step with no gene-level significance claims.
3. Evaluate 10, 25, 50, 100 and 250 features, crossing each size with inverse regularisation C of 0.1 and 1. Fit training means and standard deviations, then a class-balanced multinomial logistic regression. Each held-out observation is transformed using the training parameters.
4. Estimate mean balanced accuracy over three stratified inner folds. Take the smallest panel within one standard error of the best mean. Within a size, prefer the better mean, then smaller C. The standard error is a selection heuristic because training folds overlap.
5. Evaluate that process on five outer folds. The [outer scores](results/outer_folds.csv) average 99.57%. Repeat inner selection on all development data to lock the final model. The [tuning grid](results/tuning.csv) selected 25 features with C = 1.

Balanced accuracy averages class recalls. Here four recalls are 1, and lung recall is 26/28. Their mean is 0.9857. Macro F1 averages per-class harmonic means of precision and recall. The baseline centroid model shares the selected features and scaler. It compares classification rules, without its own independent feature search.

## 3. Separate two kinds of uncertainty

**Sampling variation.** Draw 2,000 bootstrap samples from the test set with replacement within each class. Use the same sample for both fixed models. The 2.5th and 97.5th percentiles give a balanced accuracy interval of 96.43–100% for the compact model. This conditions on the trained model and observed classes. A class with zero observed errors will still have zero errors in every such resample.

**Prediction sets.** For each calibration row compute one minus the probability assigned to its true class. At alpha 0.10, the order statistic is ceil(129 × 0.90) = 117. The resulting cutoff is 0.01745. Include a class if its probability is at least about 0.98255. An empty set indicates that no score reached this threshold. This procedure does not calibrate probabilities or identify unknown classes. The ordinary confusion matrix uses the largest score even when the prediction set is empty.

## 4. Keep stress tests separate

| Experiment | Training records | Evaluation | Question |
|---|---|---|---|
| Feature frequency | 100 stratified resamples of 512 | Rank membership at fixed k = 25 | Which features recur? |
| Negative control | Fixed 75% of development, original labels then 50 shuffles | Same 25% with original labels | Does training on noise lose signal? |
| Leakage demonstration | 30 permutations of development labels before each split | Correct ranking versus deliberately contaminated ranking | Can selection inflate a null score? |
| Missing class | All development rows except one type | All rows of omitted type | How often is a wrong answer confident? |
| Explorer | 75% of the remaining four types | Other 25% plus omitted type | What does a score threshold reject? |

The four classification stress tests use a fixed 50-feature model with C = 0.1. The interactive explorer refits each model using fewer familiar samples than the full missing-class experiment. The two sets of numbers can differ substantially. In the prostate example, the count at 90% changes from 59 to 9. Training-set composition affects the model, and its score threshold cannot be treated as a stable safeguard.

## 5. Rehearse the analysis

- Use [the confusion matrix](results/confusion.csv) to reconstruct balanced accuracy. Explain why the breast-only baseline scores 37.3% accuracy yet just 20% balanced accuracy.
- Open [the feature table](results/features.csv). Compare the first and last selection frequencies. Repeated selection suggests stability under this resampling scheme, not biological causality.
- Try 80%, 90% and 99% in [the explorer](results/explorer.html). Compare how often the retained known samples are right with how many unfamiliar samples pass.
- For a stronger follow-up, obtain a compatible independent cohort with patient IDs, assay metadata and verified feature mappings. Freeze preprocessing and evaluation before examining its outcomes.
