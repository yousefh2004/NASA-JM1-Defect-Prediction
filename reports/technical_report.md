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

## 5. Controlled Experiments

## 6. Final Evaluation and Error Analysis

## 7. Application

## 8. Limitations

## 9. Reproducibility