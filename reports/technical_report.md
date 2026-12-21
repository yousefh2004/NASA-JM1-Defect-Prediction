# Software Defect Prediction on NASA JM1 — Technical Report

## 1. Problem and Decision

## 2. Data
JM1 comes from the NASA Metrics Data Program (PROMISE repository) and describes 10,885
modules (C functions) of a real-time ground system with 21 static code metrics: McCabe
complexity measures, Halstead measures and line counts (full definitions in
`docs/data_dictionary.md`). The target `defects` marks modules with at least one
reported defect: 2,106 modules (19.35%), so the classes are imbalanced.

Data checks found that the file header is unreliable: it claims there are no missing
values (25 exist in 5 records) and swaps the class counts. Six features are near-exact
formulas of others (e.g. `t = e/18`, `b = v/3000`), which explains correlations of up
to 1.000. In addition, 1,333 modules (12.2%) report all Halstead metrics as 0 despite
a median of 30 lines of code, which indicates failed metric extraction; these modules
have a higher defect rate (24.4% vs 18.6%). All features are right-skewed (skewness
up to 46) and IQR flags up to 14.5% of values as outliers; outliers were kept because
large modules are genuine.
## 3. Preprocessing and Leakage Prevention

## 4. Models

### 4.1 KNN Implemented from Scratch
KNN was implemented with NumPy (`src/knn_scratch.py`) and verified against
scikit-learn's brute-force KNN on identical, leakage-safe inputs (6,966 fit rows,
1,742 validation rows taken from the training set only).
Agreement was 99.14–99.25% for k = 1, 3, 5 and 100% for k = 15 and 51. All
disagreements occur at exact distance ties caused by duplicate modules within the
training data; there were no differences outside ties. The scratch implementation
is therefore correct. It is about 60–180x slower because it loops in Python.

### 4.2 Baselines and Classifier Comparison
Six classifiers were compared with two baselines using 5-fold StratifiedGroupKFold
cross-validation on the training set; preprocessing was refitted inside every fold.
The most-frequent baseline reaches 80.65% accuracy but 0% recall, which shows why
ROC-AUC and PR-AUC are used as the main metrics. All six models beat the baselines
(ROC-AUC 0.57–0.73 vs 0.50; PR-AUC 0.24–0.41 vs 0.19). Random Forest (0.726),
SVM (0.720) and Logistic Regression (0.719) lead, but their differences are within
one fold standard deviation. The untuned Decision Tree (train 0.999 / validation
0.570) and KNN with k=5 (gap 0.19) clearly overfit, which motivates tuning.
Full table: `results/tables/exp0_default_models.csv`.

## 5. Controlled Experiments
### 5.1 Experiment 1 — Raw vs Scaled Features
Raw feature standard deviations range from 0.153 (`l`) to 431,358 (`e`). With raw
inputs, Euclidean distance is dominated by a few large-scale features: KNN using
only the 8 largest-scale features scores the same ROC-AUC (0.625) as with all 21
(0.621). Standardization improves KNN from 0.621 to 0.664 and the RBF SVM from 0.627
to 0.720 (recall 0.27 → 0.57); adding a log1p transform before scaling helps further
(SVM 0.725, recall 0.64) by compressing the skewed tails. A depth-5 Decision Tree,
used as a control, is unchanged (0.706) because monotonic transformations do not change
its splits. The scratch KNN shows the same pattern as scikit-learn's.
Table: `results/tables/exp1_scaling.csv`.

### 5.2 Experiment 2 — Feature Subset vs PCA
Three reductions were compared with all 21 features, each fitted inside the
cross-validation pipeline. Removing the six derived features (`t`, `e`, `b`, `v`, `n`,
`branchCount`) kept every model within ±0.005 ROC-AUC (Random Forest 0.726 → 0.730)
with 29% fewer inputs. A mutual-information filter (top 10) reduced Random Forest to
0.693 and Naive Bayes to 0.652, because it ranks features one at a time and selected
seven near-copies of module size while discarding complementary complexity and
comment features. PCA (8 components, 95.7% of the variance) lowered all models except
KNN, since maximum-variance directions are not the most discriminative ones.
The redundancy-pruned 15-feature set is used in the remaining experiments.
Table: `results/tables/exp2_feature_selection.csv`.

### 5.3 Experiment 3a — Underfitting and Overfitting
Validation curves (5-fold group CV, 15 features) show both failure modes
(`results/figures/exp3_validation_curves.png`). KNN with k = 1 reaches 0.965 training
but only 0.601 validation ROC-AUC (overfitting); validation peaks at k = 201 (0.716)
and both scores decline for larger k (underfitting, 0.701 at k = 1,601). A Decision
Tree underfits at depth 1 (0.661), is best at depth 4 (0.714) and overfits at depth 25
(training 0.999, validation 0.583). Logistic Regression shows a train–validation gap
below 0.004 at every setting: as a high-bias model it cannot overfit here, and strong
regularization (alpha = 100,000) only lowers both scores to 0.688. The untuned
defaults compared in Section 4.2 (k = 5, unlimited depth) lay in the overfitting region.

### 5.4 Experiment 3b — Hyperparameter Tuning
Grid search with 5-fold group CV on the training set (`refit=False`, test set untouched)
tuned all six classifiers. Random Forest reached the highest validation ROC-AUC
(0.743; max_depth 10, min_samples_leaf 5), followed by SVM (0.725; C 10, gamma 0.003)
and distance-weighted KNN (0.725; k = 201). Tuning helped most where the defaults
overfitted: the Decision Tree rose from 0.579 to 0.718 and KNN from 0.664 to 0.725,
while Logistic Regression was unchanged (0.719). A first grid placed the SVM and Naive
Bayes optima on the edge of their ranges; the ranges were widened and the reported
optima lie inside them. The top three models differ by less than 0.02, about twice the
fold standard deviation, so the final choice is made in Section 6 using error costs.

## 6. Final Evaluation and Error Analysis
### 6.1 Threshold Selection from Error Costs
A missed defective module (false negative) was assigned five times the cost of a false
alarm. Out-of-fold scores from 5-fold group CV on the training set were used to choose,
for each tuned model, the threshold minimising `5·FN + 1·FP`
(`results/figures/exp4a_roc_cost.png`). The tuned Random Forest had both the highest
out-of-fold ROC-AUC (0.742) and the lowest cost (4,827, against 7,023 for flagging every
module and 8,425 for flagging none). Its cost-optimal threshold of 0.362 raises recall
from 0.60 to 0.835 at the price of precision falling from 0.36 to 0.29. The cost curve is
flat around the optimum, so the choice is not sensitive to small threshold changes. KNN,
which has no class weighting, reaches a recall of only 0.05 at 0.5; its optimal threshold
of 0.166 matches the theoretical value 1/(1+5). The model and threshold were fixed
before the test set was used.

## 14. Experiment 4b — Final Evaluation on the Test Set

### Setup
- Model and threshold fixed in section 13 before this step: tuned Random Forest,
  threshold 0.3622 (read from `exp4a_thresholds.csv`, not typed by hand).
- Model trained on all 8,708 training modules; evaluated once on the 2,177 untouched
  test modules (421 defective).
- 95% confidence intervals from 1,000 bootstrap resamples of the test set (seed 42).
- Outputs: `results/tables/exp4b_test_results.csv`, `exp4b_test_predictions.csv`,
  `exp4b_final_model.json`, `results/figures/exp4b_test_evaluation.png`.
  The fitted model is saved to `models/final_model.joblib` (not tracked by Git;
  re-created by running `python -m src.exp4b_final_test`).

### Results (test set)

| Rule | Threshold | Precision | Recall | F1 | Flagged | TP | FP | FN | TN | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chosen (validation) | 0.3622 | 0.2653 | 0.7720 | 0.3949 | 56.3% | 325 | 900 | 96 | 856 | 1380 |
| default 0.5 (reference) | 0.5000 | 0.3524 | 0.5986 | 0.4437 | 32.8% | 252 | 463 | 169 | 1293 | 1308 |
| flag nothing | — | — | 0.0000 | — | 0% | 0 | 0 | 421 | 1756 | 2105 |
| flag everything | — | 0.1934 | 1.0000 | 0.3241 | 100% | 421 | 1756 | 0 | 0 | 1756 |

- ROC-AUC 0.7117 (95% CI 0.6835–0.7413); PR-AUC 0.4136 (base rate 0.1934).
- Recall 0.772 (95% CI 0.732–0.813); precision 0.265 (95% CI 0.242–0.290).
- Brier score 0.1916.

### Observations
- Test ROC-AUC (0.712) is 0.03 below the cross-validated 0.742, as expected from
  selecting the best of many settings and from the smaller test set.
- On the test set the validation-chosen threshold cost 72 more than 0.5 (1,380 vs
  1,308), but the bootstrap interval of this difference (−21 to 161) includes zero,
  consistent with the flat cost curve in section 13. The threshold is **not** changed
  after seeing the test set, because that would turn the test set into validation data.
- Both thresholds beat the trivial rules (flag everything 1,756; flag nothing 2,105).
- The scores are not calibrated probabilities: in every reliability bin the observed
  defect rate is below the mean score (e.g. scores near 0.6 → about 37% defective),
  an effect of `class_weight="balanced"`. The application therefore shows a risk score,
  not a probability.

### Failure cases
- Missed defective modules are small (median loc 11, v(g) 2), the same profile as
  correctly cleared modules (median loc 10, v(g) 2): the metrics carry no signal that
  separates a small defective module from a small clean one.
- The ten most confident misses are two groups of identical tiny modules (loc 5 and
  loc 4, v(g) 1), all scored 0.09–0.10.
- False alarms are larger modules (median loc 36, v(g) 5): the model treats size as
  risk, which is correct on average but not for every large module.
- Halstead-zero modules (211 in the test set) are handled well (ROC-AUC 0.775,
  recall 0.94) because they tend to be large.

## 7. Application

## 8. Limitations

## 9. Reproducibility