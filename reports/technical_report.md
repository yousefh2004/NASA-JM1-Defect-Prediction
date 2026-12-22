# Software Defect Prediction on NASA JM1 — Technical Report

## 1. Problem and Decision
Software teams cannot review or test every module with the same effort. This project
supports one decision: **which modules of a C code base should be prioritised for code
review and extra testing**, using only static code metrics that can be computed
automatically before release. A module is predicted *defective* if it is likely to have
at least one reported defect.

Missing a defective module (false negative) is assumed to cost five times as much as
reviewing a clean module unnecessarily (false positive). Accuracy is therefore not used:
a model that flags nothing reaches 80.7% accuracy and finds no defects. Models are
compared by ROC-AUC and PR-AUC (ranking quality), and the final decision threshold
minimises the error cost `5·FN + 1·FP`.

**Result.** The final model, a tuned Random Forest on 15 features with a threshold of
0.362, reached a test ROC-AUC of 0.712 (95% CI 0.684–0.741). It found 77% of the
defective test modules while flagging 56% of all modules (precision 0.27), for an error
cost of 1,380, against 1,756 for reviewing every module and 2,105 for reviewing none.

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
**Pipeline.** Every model is a scikit-learn `Pipeline`: drop the six derived features
(Section 5.2) → median imputation (25 missing values in 5 records) → standard scaling →
classifier. The pipeline is fitted on the training part of each cross-validation fold
only, so imputation medians and scaling statistics never see validation or test data.
No records were removed: outliers are genuine large modules (Section 2), and class
imbalance is handled with balanced class weights and a cost-based threshold instead of
resampling.

**Duplicate leakage.** 25% of the training modules (2,178 of 8,708) share their complete
feature vector with at least one other module, and 88 such groups carry conflicting
labels. A plain stratified 80/20 split placed 501 test modules (23%) into groups that also
occurred in training, so the model would partly be tested on modules it had memorised.

**Group-aware split.** Modules with identical feature vectors form one group (8,824
groups). `StratifiedGroupKFold` (5 folds, shuffled, seed 42) keeps every group on one
side; its first fold is the fixed 80/20 holdout: 8,708 training and 2,177 test modules,
19.35% and 19.34% defective, with no shared groups. The same group folds are used for
every cross-validation in the project. The test set was used once, in Section 6.2.

**Measured effect.** Cross-validation with ordinary random folds overestimates ROC-AUC:
0.748 instead of 0.726 for the default Random Forest (+0.022) and 0.755 instead of 0.743
for the tuned one (+0.012). The less a model memorises, the smaller the optimism
(`results/tables/leakage_check.csv`).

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

### 6.2 Test-Set Evaluation
The tuned Random Forest, trained on all 8,708 training modules, was evaluated once on the
2,177 test modules with the threshold fixed in Section 6.1
(`results/figures/exp4b_test_evaluation.png`). It reached a ROC-AUC of 0.712 (95% bootstrap
CI 0.684–0.741), 0.03 below the cross-validated estimate, and found 77.2% of defective
modules (325 of 421) while flagging 56% of modules, at a precision of 0.265. Its error cost
(1,380) is well below flagging every module (1,756) or none (2,105). A threshold of 0.5 would
have cost 1,308 on the test set; the bootstrap interval of the difference (−21 to 161)
includes zero, and the threshold was not changed after the test set was seen. The scores
are not calibrated: observed defect rates lie below the mean score in every reliability
bin, so they are reported as risk scores, not probabilities.

### 6.3 Error Analysis
Missed defective modules are small (median 11 lines, cyclomatic complexity 2) and are
indistinguishable in their metrics from small clean modules; the ten most confident misses
are two groups of identical 4–5-line modules. False alarms are larger modules (median 36
lines, complexity 5). The model therefore encodes "larger and more complex means riskier",
which holds on average but cannot detect defects in small modules. Modules whose Halstead
metrics are all zero (an extraction error) were handled well (recall 0.94).

### 6.4 Robustness
Perturbed copies of the test set were scored by the unchanged final model
(`results/figures/exp5_robustness.png`). The model is robust to measurement noise
(ROC-AUC −0.02 at 50% multiplicative noise) and degrades gradually with missing values
(−0.013 at 10% and −0.075 at 50% of cells missing, imputed with the training median).
Setting the Halstead metrics to zero, the extraction error found in the data, changes
ROC-AUC by less than 0.006, which confirms that the model relies mainly on line counts;
removing `lOBlank` or `loc` entirely costs 0.044 and 0.032. The main failure case is a
size shift: multiplying line and token counts by 0.5 or 2 leaves the ranking almost
intact (ROC-AUC 0.69–0.71) but changes the share of flagged modules from 32% to 71%,
because the threshold is tied to JM1's absolute sizes. The threshold must therefore be
re-selected before the model is used on another project.

## 7. Application
A Streamlit application (`app.py`) supports one decision: whether a module should be
prioritised for review. The user enters the 15 model features of a module, pre-filled
with training medians. The app shows a risk score, the fixed threshold (0.362) and the
module's rank among training modules. Because the scores are not calibrated (Section
6.2), it does not present them as probabilities; instead it reports how often training
modules with a similar score were actually defective (for example, 20% of the 1,508
training modules scoring 0.41–0.51, against a base rate of 19%). Warnings, each derived
from an experiment, appear when inputs lie outside the training range (Section 6.4),
when all Halstead metrics are zero (Section 2) or when the module has fewer than 15 lines
(Section 6.3). A limitations section states the test recall and precision and that the
threshold must be re-selected before the tool is used on another project.

## 8. Limitations
- **One project, one language.** All data come from JM1, a single NASA C system from the
  early 2000s. Transfer to other projects was not tested; Section 6.4 shows that a change
  in how lines are counted moves the share of flagged modules from 32% to 71%, so the
  threshold must be re-selected on local data.
- **Label quality.** `defects` records reported defects only. 88 groups of identical
  modules have conflicting labels, which caps achievable accuracy, and 12% of modules have
  failed Halstead extraction.
- **Limited signal.** Static metrics mainly measure size and complexity. The model ranks
  modules only moderately well (ROC-AUC 0.71) and cannot find defects in small modules
  (Section 6.3).
- **Uncalibrated scores.** Balanced class weights inflate the scores, so they are shown as
  risk scores, not probabilities.
- **Assumed costs.** The 5:1 cost ratio is an assumption; another ratio gives another
  threshold (change `COST_FN` in `src/exp4a_threshold.py`).
- **Small test set.** With 2,177 test modules the ROC-AUC interval is about ±0.03, and the
  difference between the chosen threshold and 0.5 is not statistically clear.
- **Selection optimism.** The best grid-search score (0.743) was 0.03 above the test
  result because it is the maximum over many settings.

## 9. Reproducibility
- **Environment.** Python 3.12 with the exact package versions in `requirements.txt`.
- **Randomness.** Every split, model and resampling uses seed 42. A full re-run of all
  scripts on a second computer reproduced every result; the only differences were run
  times and the fourth decimal of a few KNN and PCA rows (exact distance ties between
  duplicate modules and floating-point rounding).
- **Order.** The scripts read each other's outputs and must run in this order:
  `exp0_default_models`, `exp1_scaling`, `exp2_feature_selection`,
  `exp3_validation_curves`, `exp3b_tuning` (writes `exp3b_best_params.json`),
  `exp4a_threshold`, `exp4b_final_test` (saves `models/final_model.joblib`),
  `exp5_robustness`, `leakage_check`. Each runs with `python -m src.<name>`; the README
  lists all commands.
- **Runtime.** `exp3b_tuning` is the slowest step: about 2.5 minutes on a 20-core desktop
  and about 20 minutes on a laptop. Every other script finishes in under two minutes.
- **Untracked file.** The fitted model is not stored in Git (`*.joblib` is ignored). It is
  re-created by `exp4b_final_test`, or by the application on its first start.