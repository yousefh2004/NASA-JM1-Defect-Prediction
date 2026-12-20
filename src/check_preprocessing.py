"""Sanity checks for the cleaning + preprocessing stage.

Proves, with numbers, that:
  1. the pipeline output has no missing values and the expected shape
  2. the imputation medians and scaling means come from the TRAINING set only
  3. the log transform removes most of the skew
  4. with a quick Logistic Regression, the whole thing runs end-to-end
     (5-fold CV on the training set; the test set is not used)
Run:  python src/check_preprocessing.py
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import CV_FOLDS, METRICS, SEED
from data import get_split
from preprocess import make_pipeline, make_preprocessor

warnings.filterwarnings("ignore")

X_tr, X_te, y_tr, y_te = get_split()
prep = make_preprocessor().fit(X_tr)          # fitted on TRAIN only
Z_tr, Z_te = prep.transform(X_tr), prep.transform(X_te)

print("1) Output check")
print(f"   train {X_tr.shape} -> {Z_tr.shape},  test {X_te.shape} -> {Z_te.shape}")
print(f"   NaN after pipeline: train {np.isnan(Z_tr).sum()}, test {np.isnan(Z_te).sum()}")

print("\n2) Where do the learned numbers come from?")
imp = prep.named_transformers_["metrics"].named_steps["impute"]
col = "v"
i = METRICS.index(col)
full = pd.concat([X_tr, X_te])
print(f"   median of '{col}' used by the imputer : {imp.statistics_[i]:.2f}")
print(f"   median of '{col}' in TRAIN            : {X_tr[col].median():.2f}   <- same")
print(f"   median of '{col}' in train+test       : {full[col].median():.2f}   <- different, not used")
scaler = prep.named_transformers_["metrics"].named_steps["scale"]
print(f"   scaler mean of log1p('{col}')          : {scaler.mean_[i]:.4f}")
print(f"   scaled TRAIN column: mean {Z_tr[:, i].mean():.4f}, std {Z_tr[:, i].std():.4f}  (exactly 0 / 1)")
print(f"   scaled TEST column : mean {Z_te[:, i].mean():.4f}, std {Z_te[:, i].std():.4f}  (close, not exact)")

print("\n3) Skewness before -> after log1p (train)")
log_only = make_preprocessor(scale=False, log=True).fit(X_tr).transform(X_tr)
for c in ["loc", "v(g)", "v", "e"]:
    j = METRICS.index(c)
    print(f"   {c:>5}: {X_tr[c].skew():7.2f} -> {pd.Series(log_only[:, j]).skew():5.2f}")

print("\n4) End-to-end run: Logistic Regression, 5-fold CV ROC-AUC on the training set")
cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
for name, kw in [("raw (impute only)", dict(scale=False, log=False)),
                 ("scaled", dict(scale=True, log=False)),
                 ("log + scaled", dict(scale=True, log=True))]:
    s = cross_val_score(make_pipeline(LogisticRegression(max_iter=5000), **kw),
                        X_tr, y_tr, cv=cv, scoring="roc_auc")
    print(f"   {name:<18} AUC {s.mean():.3f} (+/- {s.std():.3f})")
