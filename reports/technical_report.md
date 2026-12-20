# Software Defect Prediction on NASA JM1 — Technical Report

## 1. Problem and Decision

## 2. Data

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

## 6. Final Evaluation and Error Analysis

## 7. Application

## 8. Limitations

## 9. Reproducibility