"""Preprocessing pipeline (everything that LEARNS something from the data).

    metrics:  median imputation -> log1p (optional) -> standard scaling (optional)
    flag:     passed through unchanged (already 0/1)

All of it sits inside one scikit-learn Pipeline together with the model.
When cross-validation fits the pipeline on 4 folds, the medians, means and
standard deviations are computed from those 4 folds only, never from the
validation fold or the test set. That is what prevents preprocessing leakage.

Why each step:
  * median imputation: fills the hidden-missing Halstead values (set to NaN in
    data.py). The median is robust to the huge skew; the mean would be pulled
    up by a few giant modules.
  * log1p = log(1 + x): every metric is extremely right-skewed (e goes up to
    31 million). The log turns "a few giants + many small" into a bell shape,
    so distances and linear weights are not dominated by the giants.
    log1p instead of log because many values are 0 (log(0) is undefined).
  * StandardScaler: (x - mean) / std, so every feature has the same scale.
    Required by distance-based models (KNN, SVM); trees do not need it.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import METRICS, MISSING_FLAG


def make_preprocessor(scale=True, log=True, metrics=METRICS, use_flag=True):
    """scale / log switches exist for experiment 1 (raw vs log vs scaled).
    metrics / use_flag let experiments remove features."""
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", StandardScaler()))

    transformers = [("metrics", Pipeline(steps), list(metrics))]
    if use_flag:
        transformers.append(("flag", "passthrough", [MISSING_FLAG]))
    return ColumnTransformer(transformers)


def make_pipeline(model, scale=True, log=True, reducer=None, **columns):
    """preprocess -> (optional feature selection / PCA) -> model"""
    steps = [("prep", make_preprocessor(scale=scale, log=log, **columns))]
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("model", model))
    return Pipeline(steps)
