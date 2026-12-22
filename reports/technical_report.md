# Software Defect Prediction on NASA JM1 — Technical Report

## 1. Problem and Decision

Software teams cannot review or test every module with the same level of effort. This project focuses on identifying which modules in a C codebase should receive more attention during code review and testing, using static code metrics available before release.

A module is considered defective if it has at least one reported defect.

Missing a defective module (false negative) is assumed to be five times more costly than reviewing a clean module unnecessarily (false positive). For this reason, accuracy is not used as the main evaluation metric. Instead, models are compared using ROC-AUC and PR-AUC, with the final decision threshold selected to minimise the error cost:

`5·FN + 1·FP`

**Final Result:** The tuned Random Forest model, using 15 features and a threshold of 0.362, achieved a test ROC-AUC of 0.712 (95% CI: 0.684–0.741). It identified 77% of defective test modules while flagging 56% of all modules, with a precision of 0.27. Its error cost was 1,380, compared with 1,756 when reviewing every module and 2,105 when reviewing none.

## 2. Data

The JM1 dataset comes from the NASA Metrics Data Program (PROMISE repository). It contains 10,885 modules (C functions) from a real-time ground system, with 21 static code metrics covering McCabe complexity, Halstead measures, and lines of code.

The target column, `defects`, indicates whether a module has at least one reported defect. A total of 2,106 modules (19.35%) are defective, making the dataset imbalanced.

During data inspection, several issues were identified:

- The file header incorrectly reports no missing values, although 25 missing values exist across 5 records.
- Six features are derived from other features through near-exact formulas, resulting in correlations reaching 1.000.
- 1,333 modules (12.2%) have all Halstead metrics equal to zero despite having a median of 30 lines of code, suggesting metric extraction issues.
- All features are right-skewed, with skewness reaching 46. Outliers were kept because they can represent genuinely large modules.

Modules with zero Halstead metrics also showed a higher defect rate (24.4% compared with 18.6%).

## 3. Preprocessing and Leakage Prevention

All models use a scikit-learn Pipeline with the following steps:

1. Remove the six derived features.
2. Fill missing values using the median.
3. Apply standard scaling.
4. Train the classifier.

Each preprocessing step is fitted only on the training portion of each cross-validation fold to prevent information from reaching the validation or test data.

No records were removed. Class imbalance was handled using balanced class weights and a cost-based decision threshold rather than resampling.

**Duplicate Leakage**

During inspection, 2,178 of the 8,708 training modules (25%) were found to share identical feature values with other modules. Some identical groups also had conflicting labels.

A normal stratified 80/20 split placed 501 test modules (23%) in groups that also appeared in training. This could allow models to perform well by recognising previously seen modules rather than learning general patterns.

**Group-Aware Split**

To prevent this, modules with identical feature vectors were kept in the same group. This resulted in 8,824 groups.

`StratifiedGroupKFold` with 5 folds, shuffling, and seed 42 was used for splitting and cross-validation.

The first fold was selected as the final 80/20 split:

- Training records: 8,708
- Testing records: 2,177
- Defect distribution: 19.35% in training and 19.34% in testing.
- No identical feature groups were shared between training and testing.

The test set was kept untouched until the final evaluation.

**Effect of Preventing Leakage**

Ordinary random cross-validation produced higher ROC-AUC scores than group-based cross-validation:

- Default Random Forest: 0.748 vs 0.726.
- Tuned Random Forest: 0.755 vs 0.743.

This confirmed that ordinary splitting can overestimate model performance.

## 4. Models

### 4.1 KNN Implemented from Scratch

KNN was implemented using NumPy in `src/knn_scratch.py` and compared with scikit-learn's brute-force KNN using the same training and validation data.

The results showed 99.14–99.25% agreement for k = 1, 3, and 5, and 100% agreement for k = 15 and 51.

All differences occurred when multiple neighbours had exactly the same distance, caused by duplicate modules. This confirmed that the implementation behaved correctly.

The custom implementation was approximately 60–180 times slower because it performs calculations through Python loops.

### 4.2 Baselines and Classifier Comparison

Six classifiers were compared against two baseline models using 5-fold StratifiedGroupKFold cross-validation.

The most-frequent baseline achieved 80.65% accuracy but failed to identify any defective modules. This highlighted why accuracy alone is not suitable for this dataset.

All six classifiers performed better than the baselines:

- ROC-AUC: 0.57–0.73 compared with 0.50.
- PR-AUC: 0.24–0.41 compared with 0.19.

Random Forest achieved the highest ROC-AUC (0.726), followed closely by SVM (0.720) and Logistic Regression (0.719).

The untuned Decision Tree and KNN models showed clear signs of overfitting, which led to further experiments and hyperparameter tuning.

Full results: `results/tables/exp0_default_models.csv`.

## 5. Controlled Experiments

### 5.1 Experiment 1 — Raw vs Scaled Features

The original features had very different scales, with standard deviations ranging from 0.153 for `l` to 431,358 for `e`.

This caused distance-based models such as KNN to be influenced mainly by features with larger values.

Standardization improved performance:

- KNN ROC-AUC increased from 0.621 to 0.664.
- RBF SVM ROC-AUC increased from 0.627 to 0.720.
- SVM recall increased from 0.27 to 0.57.

Applying a log1p transformation before scaling improved SVM further, reaching a ROC-AUC of 0.725 and recall of 0.64.

The Decision Tree remained unchanged at 0.706, as expected, because feature scaling does not affect its splitting decisions.

The custom KNN implementation showed the same behaviour as scikit-learn's implementation.

Results: `results/tables/exp1_scaling.csv`.

### 5.2 Experiment 2 — Feature Subset vs PCA

Three feature reduction approaches were compared with the original 21 features.

Removing the six derived features (`t`, `e`, `b`, `v`, `n`, and `branchCount`) reduced the number of features by 29% while keeping model performance almost unchanged. Random Forest improved slightly from 0.726 to 0.730 ROC-AUC.

The mutual-information approach using the top 10 features reduced performance for Random Forest and Naive Bayes because it selected several similar module-size features while missing other useful information.

PCA with 8 components, retaining 95.7% of the variance, also reduced performance for most models except KNN.

Based on these results, the 15-feature set without redundant features was selected for the remaining experiments.

Results: `results/tables/exp2_feature_selection.csv`.

### 5.3 Experiment 3a — Underfitting and Overfitting

Validation curves were used to study how model complexity affects performance.

The results showed clear examples of both underfitting and overfitting:

- KNN with k = 1 achieved 0.965 training ROC-AUC but only 0.601 validation ROC-AUC. Performance peaked at k = 201, reaching 0.716.
- The Decision Tree performed poorly at depth 1 (0.661), reached its best result at depth 4 (0.714), and overfitted at depth 25.
- Logistic Regression showed a very small difference between training and validation scores, remaining below 0.004 across the tested settings.

These results helped identify suitable parameter ranges for the next experiment.

Results: `results/figures/exp3_validation_curves.png`.

### 5.4 Experiment 3b — Hyperparameter Tuning

Grid search with 5-fold group cross-validation was used to tune all six classifiers. The test set remained untouched during this process.

Random Forest achieved the highest validation ROC-AUC of 0.743 with:

- `max_depth = 10`
- `min_samples_leaf = 5`

Other strong results included:

- SVM: 0.725 ROC-AUC.
- Distance-weighted KNN: 0.725 ROC-AUC.
- Decision Tree improved from 0.579 to 0.718.
- KNN improved from 0.664 to 0.725.

The top three models performed closely, so the final model selection was based on the error costs and threshold analysis in the next section.

## 6. Final Evaluation and Error Analysis

### 6.1 Threshold Selection from Error Costs

Missing a defective module was assigned five times the cost of a false alarm.

Out-of-fold predictions from 5-fold group cross-validation were used to find the threshold that minimises:

`5·FN + 1·FP`

The tuned Random Forest achieved the highest out-of-fold ROC-AUC (0.742) and the lowest error cost (4,827).

Its selected threshold was 0.362, increasing recall from 0.60 to 0.835 while reducing precision from 0.36 to 0.29.

The model and threshold were fixed before evaluating the test set.

Results: `results/figures/exp4a_roc_cost.png`.

### 6.2 Test-Set Evaluation

The tuned Random Forest was trained on all 8,708 training modules and evaluated once on the 2,177 test modules.

The results were:

- ROC-AUC: 0.712.
- 95% bootstrap confidence interval: 0.684–0.741.
- Recall: 77.2% (325 out of 421 defective modules).
- Precision: 0.265.
- Flagged modules: 56% of the test set.
- Error cost: 1,380.

The model achieved a lower error cost than reviewing every module (1,756) or reviewing none (2,105).

The scores are not calibrated probabilities, so they are treated as risk scores rather than direct defect probabilities.

Results: `results/figures/exp4b_test_evaluation.png`.

### 6.3 Error Analysis

The analysis showed that missed defective modules were generally small, with a median of 11 lines of code and cyclomatic complexity of 2.

These modules often had metrics similar to clean modules of the same size, making them difficult to distinguish.

False alarms were generally larger, with a median of 36 lines and complexity of 5.

This suggests that the model relies heavily on module size and complexity. While this works reasonably well overall, it makes detecting defects in small modules more difficult.

Modules with all Halstead metrics equal to zero were handled well, with a recall of 0.94.

### 6.4 Robustness

The final model was tested against different changes to the test data without retraining it.

The results showed:

- Measurement noise reduced ROC-AUC by only 0.02 at 50% noise.
- Missing values caused gradual performance drops, from 0.013 at 10% missing values to 0.075 at 50%.
- Setting all Halstead metrics to zero changed ROC-AUC by less than 0.006.
- Removing `lOBlank` or `loc` caused larger drops of 0.044 and 0.032.

The main limitation appeared when module sizes changed. Multiplying line and token counts by 0.5 or 2 kept ROC-AUC between 0.69 and 0.71, but changed the percentage of flagged modules from 32% to 71%.

This means the decision threshold should be recalculated before applying the model to another project.

Results: `results/figures/exp5_robustness.png`.

## 7. Application

A Streamlit application (`app.py`) was developed to demonstrate how the final model can be used.

Users enter the 15 required features of a module, with training medians provided as default values.

The application displays:

- The module's risk score.
- The selected threshold (0.362).
- The module's rank compared with training modules.
- How often modules with similar scores were defective.

Since the model scores are not calibrated probabilities, the application avoids presenting them as such.

It also provides warnings when inputs fall outside the training range, when all Halstead metrics are zero, or when a module contains fewer than 15 lines of code.

A limitations section explains the model's performance and the need to recalculate the threshold before using it on another project.

## 8. Limitations

The project has several limitations:

- **Dataset scope:** The data come from a single NASA C project. Performance on other projects and programming languages has not been tested.
- **Label quality:** Some identical modules have conflicting defect labels, and around 12% of modules have missing Halstead metric information.
- **Limited prediction ability:** Static metrics mainly capture module size and complexity. The model has moderate predictive performance and struggles with small defective modules.
- **Uncalibrated scores:** The model outputs risk scores rather than calibrated probabilities.
- **Assumed error costs:** The 5:1 cost ratio is an assumption. Different costs would produce a different decision threshold.
- **Test-set size:** The 2,177 test modules result in some uncertainty in the final ROC-AUC estimate.
- **Model selection:** The best cross-validation result was slightly higher than the final test result, which is expected when selecting the best result from multiple parameter settings.

## 9. Reproducibility

The project was tested on a second computer to check that the results could be reproduced.

- **Environment:** Python 3.12, using the package versions listed in `requirements.txt`.
- **Randomness:** All splits, models, and resampling operations use seed 42.
- **Results:** The second run reproduced the reported results. Minor differences appeared only in execution times and the fourth decimal place of a few KNN and PCA results.
- **Execution order:** The experiment scripts must be executed in the following order:

  1. `exp0_default_models`
  2. `exp1_scaling`
  3. `exp2_feature_selection`
  4. `exp3_validation_curves`
  5. `exp3b_tuning`
  6. `exp4a_threshold`
  7. `exp4b_final_test`
  8. `exp5_robustness`
  9. `leakage_check`

Each script can be executed using:

`python -m src.<name>`

The README contains the complete execution instructions.

The final trained model is recreated by `exp4b_final_test` or when the application is started for the first time.

## 10. AI Use Disclosure

An AI assistant was used during the project to help with:

- **Documentation:** Help writing and editing the report, experiment log, data dictionary, and README.
- **Result checking:** Reviewing results at each stage to check their correctness and consistency.
- **Code assistance:** Occasionally helping with writing and debugging parts of the code.