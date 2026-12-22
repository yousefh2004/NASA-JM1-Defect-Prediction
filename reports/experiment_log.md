# Experiment Log

## 1. Initial Data Inspection

**Dataset:** NASA JM1  

Started by loading the JM1 dataset and checking its basic structure and contents.

### Results

- Total records: 10,885
- Number of features: 21
- Target column: `defects`
- Missing values: 25
- Duplicate rows: 1,973

The missing values were found in five columns:

- `uniq_Op`
- `uniq_Opnd`
- `total_Op`
- `total_Opnd`
- `branchCount`

### Class Distribution

- False: 8,779 (80.65%)
- True: 2,106 (19.35%)

### Notes

The dataset contains missing values and a considerable number of duplicate rows. Some features also have very large maximum values compared to their median values.

No changes have been made to the original dataset so far.

## 2. Outlier Analysis

We used the Interquartile Range (IQR) method to identify potential outliers across the numerical features.

### Results

The analysis showed that the percentage of potential outliers varies across features. The highest percentages were found in:

- `t`: 14.51%
- `e`: 14.51%
- `lOComment`: 13.39%
- `ev(g)`: 12.60%
- `locCodeAndComment`: 12.03%

On the other hand, `uniq_Op` had the lowest percentage at approximately 0.84%.

### Observations

Some features contain a relatively high number of values outside the IQR boundaries. This does not necessarily mean these values are incorrect, as they may represent software modules with higher complexity or size.

The `locCodeAndComment` feature also has an IQR range of zero because its first and third quartiles are both zero.

### Decision

No outliers were removed or modified. Their effect will be considered during preprocessing and model comparison.

## 3. Feature Distribution Analysis

We analyzed the numerical distributions of all 21 features using descriptive statistics and skewness.

### Results

All 21 features showed positive skewness, indicating that their distributions are concentrated toward lower values with longer tails toward higher values.

The highest skewness values were observed in:

- `e`: 46.21
- `t`: 46.21
- `locCodeAndComment`: 22.31
- `iv(g)`: 21.48
- `lOCode`: 17.63

Several features also contained a considerable percentage of zero values. For example, `locCodeAndComment` had approximately 87.97% zero values, while `lOComment` had 66.90%.

### Observations

The mean was noticeably higher than the median for many features, supporting the presence of right-skewed distributions.

The results also showed that some features contain many zero values, which should be considered when selecting suitable preprocessing techniques.

### Decision

No transformations or modifications were applied to the dataset. The distribution characteristics will be considered when comparing preprocessing approaches during model development.

## 4. Correlation Analysis

We used Pearson and Spearman correlation methods to examine relationships between the numerical features and the target variable.

### Strong Correlations Between Features

Several feature pairs showed very strong positive correlations:

- `e` and `t`: 1.000
- `v` and `b`: 0.9997
- `n` and `total_Op`: 0.9957
- `n` and `total_Opnd`: 0.9895
- `v(g)` and `branchCount`: 0.9720

These results indicate that some features may contain overlapping information.

### Correlation with the Target

The strongest Pearson correlations with `defects` were:

- `loc`: 0.2454
- `branchCount`: 0.2228
- `uniq_Opnd`: 0.2120
- `v(g)`: 0.2086
- `n`: 0.2041

No individual feature showed a particularly strong linear correlation with the target.

### Observations

The results showed substantial correlations among several software metrics. Pearson and Spearman values were also different for some feature pairs, suggesting that not all relationships are strictly linear.

### Decision

No features were removed. All features will be retained for now, and the effect of feature selection will be evaluated later through model comparison.

## 5. Data Preprocessing and Train-Test Split

Started preparing the dataset for machine learning experiments and investigating potential data leakage caused by repeated feature patterns.

### 5.1 Initial Preprocessing

A reusable scikit-learn preprocessing pipeline was created using:

- `SimpleImputer(strategy="median")` to handle missing numerical values.
- `StandardScaler()` to standardize numerical features.

The pipeline is fitted on the training data only. The fitted pipeline is then used to transform both training and testing data.

After preprocessing:

- Training data contains 8,708 records and 21 features.
- Testing data contains 2,177 records and 21 features.
- No missing values remain in either processed subset.
- All 21 features are retained.

### 5.2 Initial Stratified Split and Leakage Investigation

An initial stratified 80/20 split was performed using `train_test_split`.

A subsequent investigation identified repeated feature groups appearing in both training and testing sets:

- Overlapping feature groups: 299
- Test records belonging to overlapping groups: 501
- Percentage of test records with training overlap: 23.01%

This indicated a potential data leakage problem because records with identical feature values could appear in both subsets.

### 5.3 Group-Aware Train-Test Split

To address this issue, the splitting strategy was changed to `StratifiedGroupKFold` with:

- `n_splits=5`
- `shuffle=True`
- `random_state=42`

Feature groups were created using identical input feature values. Each group was kept entirely within either the training or testing subset.

The first fold was selected as the fixed holdout split.

**Final split results:**

| Split | Records | Class 0 | Class 1 |
|---|---:|---:|---:|
| Training | 8,708 | 80.65% | 19.35% |
| Testing | 2,177 | 80.66% | 19.34% |

The split preserved approximately the original class distribution while maintaining an 80/20 division.

### 5.4 Final Leakage Check

The updated split was evaluated by comparing feature groups across the training and testing subsets.

Results:

- Unique feature groups in training: 7,068
- Unique feature groups in testing: 1,756
- Overlapping feature groups: 0
- Training records belonging to overlapping groups: 0
- Testing records belonging to overlapping groups: 0
- Test records with training overlap: 0%

The group-aware split successfully eliminated overlap between identical feature groups in the training and testing sets.

### 5.5 Conflicting Labels

The investigation also identified 88 feature groups containing identical feature values but different target labels.

These groups were retained rather than removed. The group-aware split ensures that each such group stays within a single subset.

In the selected split:

- 69 conflicting groups were assigned to training.
- 19 conflicting groups were assigned to testing.
- 641 training records belonged to conflicting groups.
- 248 testing records belonged to conflicting groups.

This remains a limitation of the dataset because identical input features can have different defect labels.

### Decision

The group-aware stratified split was selected as the final holdout strategy because it prevents identical feature groups from appearing in both training and testing data while maintaining a similar class distribution.

No records or features were removed during this stage. The test set will remain reserved for final model evaluation and will not be used for model selection or hyperparameter tuning.




## 6. KNN Implemented from Scratch

### Implementation
`src/knn_scratch.py` implements KNN with NumPy only: Euclidean distance, the k nearest
training rows (stable sort), defect probability = share of defective neighbours,
prediction = defective if that share is above 0.5.

### Verification against scikit-learn
Same inputs for both: the training set was split once more with StratifiedGroupKFold
(seed 42) into 6,966 fit rows and 1,742 validation rows; median imputation and
standard scaling were fitted on the fit rows only. The test set was not used.
scikit-learn used `KNeighborsClassifier(algorithm="brute")`.

| k | Same prediction | Rows with distance tie | Differences outside ties | Max probability difference |
|---|---:|---:|---:|---:|
| 1 | 99.25% | 200 | 0 | 1.0000 |
| 3 | 99.14% | 373 | 0 | 1.0000 |
| 5 | 99.25% | 372 | 0 | 0.8000 |
| 15 | 100.00% | 379 | 0 | 0.2000 |
| 51 | 100.00% | 417 | 0 | 0.0588 |

### Observations
- Every disagreement occurs where the k-th and (k+1)-th neighbours are at exactly the
  same distance. Duplicate modules remain inside the training set, so such ties are
  common; each implementation picks a different but equally valid neighbour.
- Outside ties, the two implementations agree on every row, so the implementation is correct.
- The scratch version is about 60–180x slower (Python loop vs compiled code).

### Decision
The scratch KNN is verified. scikit-learn's KNN will be used in the larger experiments
for speed; the scratch version is kept for verification and manual tracing
(`src/trace_knn.py`).


## 7. Baseline and Default Classifier Comparison

### Setup
- Models: two baselines (most frequent, stratified random) and six classifiers
  (KNN k=5, Gaussian Naive Bayes, Gini Decision Tree, Random Forest 200 trees,
  Logistic Regression, RBF SVM), all with default settings.
- `class_weight="balanced"` for Decision Tree, Random Forest, Logistic Regression and SVM.
- Each model is a Pipeline (median imputation → standard scaling → classifier),
  evaluated with 5-fold StratifiedGroupKFold on the training set only (seed 42).
- The test set was not used.

### Results (mean of 5 validation folds)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train ROC-AUC | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (most frequent) | 0.8065 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1935 | 0.5000 | 0.0000 |
| Baseline (stratified) | 0.6831 | 0.1902 | 0.1958 | 0.1930 | 0.4979 | 0.1929 | 0.5053 | 0.0075 |
| KNN | 0.7803 | 0.3994 | 0.2516 | 0.3075 | 0.6631 | 0.3110 | 0.8568 | 0.1937 |
| Naive Bayes | 0.8035 | 0.4823 | 0.2089 | 0.2913 | 0.6901 | 0.3620 | 0.6911 | 0.0010 |
| Decision Tree | 0.7229 | 0.3032 | 0.3223 | 0.3116 | 0.5697 | 0.2356 | 0.9991 | 0.4294 |
| Random Forest | 0.7789 | 0.4263 | 0.4071 | 0.4161 | 0.7255 | 0.4083 | 0.9965 | 0.2709 |
| Logistic Regression | 0.7135 | 0.3524 | 0.5745 | 0.4368 | 0.7187 | 0.4058 | 0.7236 | 0.0049 |
| SVM | 0.7170 | 0.3561 | 0.5721 | 0.4390 | 0.7195 | 0.3685 | 0.7400 | 0.0205 |

### Observations
- The most-frequent baseline reaches 80.65% accuracy while detecting no defective
  module, confirming that accuracy alone is not a valid metric here.
- All six classifiers outperform both baselines on ROC-AUC and PR-AUC.
- Random Forest, SVM and Logistic Regression are close (0.719–0.726 ROC-AUC);
  differences are smaller than the fold standard deviation (~0.012).
- The unrestricted Decision Tree overfits strongly (train 0.999, validation 0.570).
- KNN with k=5 also overfits (gap 0.19).
- Naive Bayes and Logistic Regression show almost no gap (high-bias models).
- Recall at the default 0.5 threshold ranges from 0.21 (Naive Bayes) to 0.57
  (Logistic Regression), so the threshold must be chosen from error costs later.

### Reproducibility note
On a second computer KNN gave ROC-AUC 0.6635 and PR-AUC 0.3104 (here: 0.6631 / 0.3110);
accuracy, precision, recall and F1 were identical, and every other model matched exactly.
Cause: duplicate modules create exact distance ties at the k-th neighbour, and small
floating-point differences between CPUs change which tied neighbour is used. Changing
only the neighbour-search algorithm (brute vs kd_tree) on one machine produces a
similar shift (0.6635 → 0.6644). The difference (≈0.0004) is far below the fold
standard deviation (0.021) and does not affect any conclusion.

### Decision
No model is selected yet. Decision Tree depth and KNN's k will be tuned in the
hyperparameter experiment; Random Forest, Logistic Regression and SVM remain the
main candidates.

## 8. Experiment 1 — Raw vs Scaled Features

### Question
Do distance-based models (KNN, RBF SVM) depend on feature scaling, and why?

### Setup
- Feature versions: raw (median imputation only), standard (imputation + z-score),
  log + standard (imputation + log1p + z-score; all features are >= 0).
- Models: KNN from scratch (k=5), scikit-learn KNN (k=5), RBF SVM (balanced),
  and a Decision Tree (depth 5) as a control that should not depend on scale.
- Same 5 StratifiedGroupKFold folds on the training set for every model (seed 42);
  preprocessing fitted on the fit part of each fold only. Test set not used.

### Results (mean of 5 validation folds)

| Model | Features | ROC-AUC | PR-AUC | Recall | F1 |
|---|---|---:|---:|---:|---:|
| KNN scratch | raw | 0.6195 | 0.2598 | 0.1840 | 0.2389 |
| KNN scratch | standard | 0.6613 | 0.3075 | 0.2516 | 0.3059 |
| KNN scratch | log + standard | 0.6671 | 0.3034 | 0.2451 | 0.3035 |
| KNN scikit-learn | raw | 0.6209 | 0.2608 | 0.1840 | 0.2390 |
| KNN scikit-learn | standard | 0.6635 | 0.3104 | 0.2516 | 0.3075 |
| KNN scikit-learn | log + standard | 0.6676 | 0.3037 | 0.2451 | 0.3035 |
| SVM (RBF) | raw | 0.6272 | 0.3197 | 0.2653 | 0.3250 |
| SVM (RBF) | standard | 0.7195 | 0.3685 | 0.5721 | 0.4390 |
| SVM (RBF) | log + standard | 0.7251 | 0.3686 | 0.6368 | 0.4412 |
| Decision Tree (control) | raw | 0.7061 | 0.3558 | 0.6967 | 0.4192 |
| Decision Tree (control) | standard | 0.7061 | 0.3558 | 0.6967 | 0.4192 |
| Decision Tree (control) | log + standard | 0.7062 | 0.3559 | 0.6967 | 0.4192 |

Additional check (raw KNN, ROC-AUC): all 21 features 0.6209; only the 8 largest-scale
features (`e`, `t`, `v`, `n`, `total_Op`, `total_Opnd`, `loc`, `lOCode`) 0.6247.

### Observations
- Feature standard deviations range from 0.153 (`l`) to 431,358 (`e`), a ratio of
  about 2.8 million, so raw Euclidean distances are dominated by a few large features.
- Raw KNN with only the 8 largest-scale features performs the same as with all 21:
  without scaling, the other 13 features contribute nothing.
- Standardization improves KNN (0.62 → 0.66) and SVM strongly (0.63 → 0.72;
  recall 0.27 → 0.57). SVM gains more because its RBF kernel width (`gamma="scale"`)
  is derived from the overall feature variance, which raw `e` dominates.
- log + standard gives a further small gain (SVM 0.7251, recall 0.64) by compressing
  the long right tails of the skewed features.
- The Decision Tree is unaffected (0.7061 / 0.7061 / 0.7062): scaling and log are
  monotonic, so the tree finds the same splits. The 0.0001 change comes from split
  thresholds placed at midpoints, which differ between raw and log space.
- The scratch KNN reproduces the scikit-learn pattern; small AUC differences are the
  distance ties documented in section 6.

### Decision
Distance-based models must use scaled features. Standard scaling stays the default
in the pipeline; log + standard is kept as a candidate preprocessing option to be
compared during hyperparameter tuning.

## 9. Data Dictionary and Data-Quality Checks

### Purpose
Document every feature and verify the dataset against its own description.
The dictionary is generated by `src/build_data_dictionary.py` → `docs/data_dictionary.md`.

### Findings
- Six features are almost exact formulas of other features:
  `t = e/18` (99.98% of records), `e = v·d` (100%), `b = v/3000` (99.97%),
  `v = n·log2(uniq_Op + uniq_Opnd)` (99.80%), `n = total_Op + total_Opnd` (98.70%),
  `branchCount ≈ 2·v(g) − 1` (94.04%). This explains the near-perfect correlations in section 4.
- The ARFF header is wrong in three places: it claims no missing values (there are 25),
  it swaps the class counts (`false` is 8,779, not 2,106), and it names one column
  `lOCodeAndComment` instead of `locCodeAndComment`.
- 1,333 records (12.2%) have all Halstead metrics and `lOCode` equal to 0, although their
  `loc` has median 30 (max 1,129). These zeros most likely indicate failed metric
  extraction rather than true zeros. Their defect rate is 24.4% vs 18.6% for other records.

### Decision
- No data is changed. The redundant features are candidates for removal in the
  feature-selection experiment.
- The 1,333 zero-Halstead records are kept and reported as a data limitation; their
  effect may be tested later.


## 10. Experiment 2 — All Features vs Selected Subset vs PCA

### Question
Can the number of features be reduced without losing performance, and which
reduction method works best?

### Setup
- All 21 features (reference).
- Redundancy-pruned subset (15): removes `t`, `e`, `b`, `v`, `n`, `branchCount`, which
  are near-exact formulas of other features (section 9). Chosen from domain knowledge,
  without using the target.
- Mutual-information filter: `SelectKBest(mutual_info_classif, k=10)`.
- PCA: components explaining 95% of the variance, after standard scaling.
- Selection and PCA are pipeline steps, refitted on the training part of every fold.
- Models: KNN (k=5), Naive Bayes, Logistic Regression, Random Forest, RBF SVM.
- 5-fold StratifiedGroupKFold on the training set (seed 42). Test set not used.

### Results (validation ROC-AUC, mean of 5 folds)

| Model | All 21 | Pruned 15 | MI top 10 | PCA (8) |
|---|---:|---:|---:|---:|
| KNN (k=5) | 0.6631 | 0.6638 | 0.6552 | 0.6635 |
| Naive Bayes | 0.6901 | 0.6923 | 0.6523 | 0.6487 |
| Logistic Regression | 0.7187 | 0.7186 | 0.7188 | 0.7095 |
| Random Forest | 0.7255 | 0.7304 | 0.6930 | 0.7155 |
| SVM (RBF) | 0.7195 | 0.7185 | 0.7174 | 0.7122 |

PR-AUC values: `results/tables/exp2_feature_selection.csv`.
PCA: 8 components keep 95.7% of the variance; the first component alone holds 64.8%.
MI top 10 (whole training set): `loc`, `t`, `e`, `v`, `total_Op`, `n`, `lOBlank`, `i`,
`uniq_Opnd`, `d`.

### Observations
- Removing the 6 derived features costs nothing: all models stay within ±0.005
  (smaller than the fold standard deviation, ~0.012) with 29% fewer features.
- The mutual-information filter hurts Random Forest (−0.033) and Naive Bayes (−0.038).
  Its top 10 is dominated by near-copies of module size (`t`, `e`, `v`, `n`, ...),
  because a univariate filter cannot detect redundancy; complementary McCabe and
  comment features are dropped. (Unsuccessful trial.)
- PCA lowers every model except KNN (unchanged within 0.001): −0.007 to −0.041.
  PCA keeps high-variance directions, not the directions that separate the classes;
  the first component is essentially module size.
- Logistic Regression and SVM are nearly insensitive to the feature set.
- KNN values differ slightly between computers because of distance ties (section 7);
  the values here come from the machine that produced the committed CSV.

### Decision
The redundancy-pruned 15-feature set is adopted for the following experiments:
same performance with fewer, non-redundant inputs. The mutual-information filter and
PCA are not used.

## 11. Experiment 3a — Underfitting and Overfitting (Validation Curves)

### Question
How do model complexity hyperparameters move a model between underfitting and
overfitting?

### Setup
- 15 features (redundancy-pruned, section 10); pipeline: drop derived features →
  median imputation → standard scaling → classifier (`src/features.py`).
- `validation_curve` with 5-fold StratifiedGroupKFold on the training set (seed 42),
  ROC-AUC on the training and validation part of every fold. Test set not used.
- KNN: k = 1 … 1,601. Decision Tree (Gini, balanced): max_depth = 1 … 25.
  Logistic Regression (balanced): alpha = 0.01 … 100,000 (`alpha = 1/C`; `C` is
  deprecated in scikit-learn 1.10).
- Figure: `results/figures/exp3_validation_curves.png`.

### Results (ROC-AUC, selected values)

| Model | Setting | Train | Validation | Gap | Regime |
|---|---|---:|---:|---:|---|
| KNN | k = 1 | 0.9650 | 0.6011 | 0.3639 | overfitting |
| KNN | k = 201 | 0.7315 | 0.7160 | 0.0155 | best |
| KNN | k = 1,601 | 0.7021 | 0.7007 | 0.0013 | underfitting |
| Decision Tree | depth 1 | 0.6653 | 0.6610 | 0.0043 | underfitting |
| Decision Tree | depth 4 | 0.7416 | 0.7142 | 0.0274 | best |
| Decision Tree | depth 25 | 0.9985 | 0.5826 | 0.4159 | overfitting |
| Logistic Regression | alpha = 10 | 0.7216 | 0.7187 | 0.0029 | best |
| Logistic Regression | alpha = 100,000 | 0.6883 | 0.6880 | 0.0003 | underfitting |

### Observations
- KNN with k = 1 memorises the training data (train 0.965); training is below 1.0
  only because duplicate modules carry conflicting labels. Increasing k smooths the
  vote: validation peaks at k = 201, then both scores fall together (underfitting).
- The Decision Tree underfits at depth 1, is best at depth 4, and overfits strongly
  beyond depth 6 (depth 25: train 0.999, validation 0.583).
- Logistic Regression never overfits (gap ≤ 0.004): a linear model with 15 inputs
  cannot memorise the data. Strong regularization only causes underfitting.
- The default settings used in section 7 (k = 5, unlimited depth) were in the
  overfitting region, which explains their large gaps there.

### Decision
Search ranges for the hyperparameter tuning step: KNN k around 25–401, Decision
Tree depth 2–8, Logistic Regression alpha 0.1–100.

## 12. Experiment 3b — Hyperparameter Tuning

### Question
Which hyperparameters maximise validation ROC-AUC for each classifier, and how much
does tuning improve on the defaults?

### Setup
- 15 features, pipeline from `src/features.py`; training set only, test set not used.
- `GridSearchCV` with 5-fold StratifiedGroupKFold (seed 42), ROC-AUC,
  `return_train_score=True`, `refit=False`. Defaults evaluated on the same folds.
- Search ranges based on the validation curves (section 11).
- Outputs: `results/tables/exp3b_tuning_summary.csv`, `exp3b_tuning_all.csv`
  (every combination) and `exp3b_best_params.json` (used by later steps).

### Results (validation ROC-AUC)

| Model | Combinations | Default | Tuned | Std | Train | Improvement | Best parameters |
|---|---:|---:|---:|---:|---:|---:|---|
| Random Forest | 32 | 0.7305 | 0.7428 | 0.0089 | 0.8961 | +0.0123 | max_depth 10, max_features sqrt, min_samples_leaf 5 |
| SVM | 25 | 0.7185 | 0.7248 | 0.0089 | 0.7306 | +0.0063 | C 10, gamma 0.003 |
| KNN | 16 | 0.6638 | 0.7248 | 0.0110 | 0.9991 | +0.0609 | k 201, weights distance |
| Logistic Regression | 5 | 0.7186 | 0.7187 | 0.0124 | 0.7216 | +0.0001 | alpha 10 |
| Decision Tree | 30 | 0.5790 | 0.7184 | 0.0120 | 0.7404 | +0.1394 | max_depth 4, min_samples_leaf 100 |
| Naive Bayes | 9 | 0.6923 | 0.7004 | 0.0142 | 0.7008 | +0.0081 | var_smoothing 1 |

### Unsuccessful first grid
The first grid put the SVM optimum on the edge (gamma = 0.01, the smallest value,
0.7242) and the Naive Bayes optimum on the edge (var_smoothing = 0.1, the largest
value, 0.6947). Both ranges were widened; the optima moved inside the grid
(SVM 0.7248, Naive Bayes 0.7004; var_smoothing 3 gives 0.6984).

### Observations
- Random Forest is best (0.743). Its train–validation gap (0.15) is the largest
  among the tuned models apart from KNN, but its validation score is still the highest.
- The Decision Tree gains most (+0.139): the unlimited-depth default overfits.
- KNN gains +0.061 with k = 201. Its training score of 0.999 is an artefact of
  distance weighting (every training point is its own neighbour at distance 0)
  and is not evidence of overfitting.
- SVM has a ridge of near-equal settings with roughly constant C × gamma.
- The top three models are within 0.02 with fold std ≈ 0.009. The best grid score
  is slightly optimistic because it is the maximum over many settings; the final,
  unbiased estimate comes from the single test evaluation in Experiment 4.

### Decision
Carry the tuned Random Forest, SVM, KNN and Logistic Regression into Experiment 4
(threshold and cost analysis); the final model is chosen there.


## 13. Experiment 4a — Threshold Selection from Error Costs

### Question
Which decision threshold minimises the expected error cost on validation data, and
which tuned model has the lowest cost?

### Setup
- Error costs: false negative = 5, false positive = 1 (a missed defective module
  reaches users; a false alarm costs only review time).
- Out-of-fold scores on the 8,708 training modules with `cross_val_predict`
  (5-fold StratifiedGroupKFold, seed 42); every module is scored by a model that did
  not see it. Test set not used.
- Tuned models from `exp3b_best_params.json` via `src/tuned_models.py`.
  Random Forest, KNN and Logistic Regression use `predict_proba`; SVM uses
  `decision_function` (default threshold 0).
- Every distinct score value was tried as a threshold (predict defective if
  score ≥ threshold); the one with the lowest `5·FN + 1·FP` was kept.
- Outputs: `results/tables/exp4a_thresholds.csv`, `exp4a_oof_scores.csv`,
  `results/figures/exp4a_roc_cost.png`.

### Results (out-of-fold, 8,708 modules, 1,685 defective)

| Model | Rule | Threshold | Precision | Recall | F1 | Flagged | FN | FP | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | default | 0.5000 | 0.3646 | 0.6018 | 0.4541 | 31.9% | 671 | 1767 | 5122 |
| Random Forest | cost-optimal | 0.3622 | 0.2905 | 0.8350 | 0.4310 | 55.6% | 278 | 3437 | **4827** |
| SVM | default | 0.0000 | 0.3806 | 0.4955 | 0.4305 | 25.2% | 850 | 1359 | 5609 |
| SVM | cost-optimal | −0.5425 | 0.3062 | 0.7199 | 0.4296 | 45.5% | 472 | 2749 | 5109 |
| KNN | default | 0.5000 | 0.6923 | 0.0481 | 0.0899 | 1.3% | 1604 | 36 | 8056 |
| KNN | cost-optimal | 0.1660 | 0.3075 | 0.7193 | 0.4308 | 45.3% | 473 | 2730 | 5095 |
| Logistic Regression | default | 0.5000 | 0.3569 | 0.5792 | 0.4416 | 31.4% | 709 | 1759 | 5304 |
| Logistic Regression | cost-optimal | 0.4554 | 0.3104 | 0.6896 | 0.4281 | 43.0% | 523 | 2582 | 5197 |

Reference: flag nothing = 8,425; flag everything = 7,023.
ROC-AUC (out-of-fold): RF 0.7421, SVM 0.7246, KNN 0.7241, LR 0.7185.

### Observations
- Lowering the Random Forest threshold from 0.5 to 0.362 raises recall from 0.60 to
  0.835: 393 more defects are caught (worth 1,965) for 1,670 more false alarms.
- KNN is unusable at 0.5 (recall 0.05) because it has no class weighting; its optimal
  threshold 0.166 is almost exactly the theoretical cost threshold 1/(1+5) = 0.167.
- F1 is highest at the default thresholds, but F1 ignores the 5:1 cost ratio and is
  therefore not the selection criterion.
- The Random Forest cost curve is flat between about 40% and 56% flagged
  (0.554–0.57 per module), so the chosen threshold is not fragile.

### Decision
Final model: tuned Random Forest with threshold 0.3622, fixed before the test set
is used. It is evaluated once on the test set in Experiment 4b.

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
## 15. Experiment 5 — Robustness to Missing Values, Noise and Shift

### Setup
- Final model and threshold unchanged (tuned Random Forest, 0.3622). Only **copies**
  of the test set were perturbed; the model was not refitted.
- Perturbations (random ones repeated 5 times with seeds 42–46, results averaged):
  - missing values: a share of the 15 model-feature cells set to missing (imputed
    with the training median by the pipeline);
  - measurement noise: every value multiplied by (1 + N(0, σ)), clipped at 0;
  - size shift: line and token counts multiplied by a factor 0.5–2 (covariate shift,
    e.g. a different line-counting tool or coding style);
  - Halstead extraction failure: Halstead metrics set to 0 for a share of modules
    (the data error found in section 9);
  - one feature entirely missing, for each of the 15 features.
- Outputs: `results/tables/exp5_robustness.csv`, `exp5_single_feature_missing.csv`,
  `results/figures/exp5_robustness.png`.

### Results (clean test set: ROC-AUC 0.7117, recall 0.772, flagged 56.3%)

| Perturbation | Level | ROC-AUC | Recall | Flagged | Cost/module |
|---|---:|---:|---:|---:|---:|
| Missing values | 10% | 0.6986 | 0.7838 | 58.5% | 0.6423 |
| Missing values | 50% | 0.6364 | 0.8361 | 70.6% | 0.7030 |
| Noise | σ = 0.1 | 0.7093 | 0.7777 | 56.1% | 0.6258 |
| Noise | σ = 0.5 | 0.6900 | 0.7411 | 52.9% | 0.6359 |
| Size shift | ×0.5 | 0.7035 | 0.5796 | 32.5% | 0.6192 |
| Size shift | ×2 | 0.6900 | 0.8670 | 71.5% | 0.6757 |
| Halstead failure | 100% of modules | 0.7063 | 0.8480 | 64.3% | 0.6256 |
| `lOBlank` missing | — | 0.6678 | 0.8361 | 73.1% | 0.7281 |
| `loc` missing | — | 0.6801 | 0.7672 | 57.8% | 0.6550 |

### Observations
- Noise: robust (σ = 0.5 lowers ROC-AUC by 0.02 only).
- Missing values: graceful degradation (−0.013 at 10%, −0.075 at 50%); more modules
  are flagged because median imputation makes modules look alike.
- Size shift is the main failure case: ranking quality barely changes (ROC-AUC
  0.69–0.71), but the share of modules flagged ranges from 32% to 71% because the
  threshold and the tree splits are tied to JM1's absolute sizes. The model gives no
  warning when this happens; the threshold must be re-selected on data from a new
  project.
- Halstead extraction failure has almost no effect (−0.005 even for all modules):
  the model relies mainly on line counts.
- The most important single features are `lOBlank` (−0.044) and `loc` (−0.032); every
  other feature costs less than 0.006, because its information is duplicated.

### Decision
The application warns when inputs are outside the training range and states that
the threshold is calibrated for JM1-style measurements only.

## 16. Application — Streamlit Decision-Support Tool

### Setup
- `app.py` (run with `python -m streamlit run app.py`). It loads the final model from
  `models/final_model.joblib`, or trains and saves it on first start if the file is
  missing (the file is not tracked by Git).
- The user enters the 15 model features of one module (pre-filled with training
  medians); the derived features are not requested.

### Design decisions
- The output is a **risk score**, not a probability, because the reliability curve in
  section 14 shows the scores are not calibrated. Next to it the app reports how many
  training modules with a similar score (±0.05, out-of-fold scores from section 13)
  were actually defective, and the module's rank among all training modules.
- The decision uses the threshold fixed in section 13 (0.362).
- Automatic warnings, each based on an experiment: values outside the training range
  (size shift, section 15), all Halstead metrics 0 (extraction error, section 9) and
  modules under 15 lines (most missed defects, section 14).
- A limitations section reads the test recall and precision from
  `exp4b_final_model.json` instead of hard-coding them.

### Checks
| Input | Risk score | Decision | Similar training modules defective | Warnings |
|---|---:|---|---:|---|
| Training median module | 0.463 | Flag for review | 20% (1,508 modules) | none |
| Small module (loc 5, v(g) 1) | 0.159 | No flag | 6% (1,200 modules) | small module |
| loc 5,000, all Halstead 0 | 0.583 | Flag for review | — | outside range (`loc`); Halstead all 0 |

A cold start without the saved model retrained it and gave the same score (0.463).


## 17. Leakage Check and Full Reproduction

### Leakage check (`src/leakage_check.py`)
25.0% of the training modules (2,178 of 8,708) share their complete feature vector with
another module. Cross-validation on the training set with ordinary random folds
(StratifiedKFold) was compared with the group folds used everywhere in the project.

| Model | Random folds | Group folds | Optimism |
|---|---:|---:|---:|
| Random Forest (default, 21 features) | 0.7476 | 0.7255 | +0.022 |
| Random Forest (tuned, 15 features) | 0.7548 | 0.7428 | +0.012 |

Random folds overestimate ROC-AUC because copies of a module land in both the training
and the validation part. The deeper default forest memorises more and gains more from
the leak. Table: `results/tables/leakage_check.csv`.

### Full reproduction
All scripts were re-run in README order on a clean copy of `develop` on a second
computer. Every committed result was reproduced. The only differences were run-time
columns and the fourth decimal of a few rows: KNN (exact distance ties) and the PCA
Random Forest PR-AUC (0.3836 vs 0.3837, floating-point rounding).

