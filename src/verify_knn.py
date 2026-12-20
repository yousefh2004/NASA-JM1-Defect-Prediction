import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from src.knn_scratch import KNNScratch
from src.load_data import load_dataset
from src.preprocess_data import (create_feature_groups, create_preprocessing_pipeline,
                                 prepare_features, split_dataset)

RESULTS_DIR = Path("results/tables")

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
fit_idx, val_idx = next(cv.split(X_train, y_train, train_groups))

prep = create_preprocessing_pipeline()
X_fit = prep.fit_transform(X_train.iloc[fit_idx])
X_val = prep.transform(X_train.iloc[val_idx])
y_fit = y_train.iloc[fit_idx].to_numpy()

sorted_dist = np.array([np.sort(np.sqrt(((X_fit - x) ** 2).sum(axis=1)))[:60]
                        for x in X_val])

rows = []
for k in [1, 3, 5, 15, 51]:
    t0 = time.perf_counter()
    scratch = KNNScratch(n_neighbors=k).fit(X_fit, y_fit)
    p_s = scratch.predict_proba(X_val)[:, 1]
    pred_s = scratch.predict(X_val)
    t_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    lib = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(X_fit, y_fit)
    p_l = lib.predict_proba(X_val)[:, 1]
    pred_l = lib.predict(X_val)
    t_l = time.perf_counter() - t0

    tie = np.isclose(sorted_dist[:, k - 1], sorted_dist[:, k])
    same = np.isclose(p_s, p_l)
    rows.append({
        "k": k,
        "same_prediction_%": round(100 * (pred_s == pred_l).mean(), 2),
        "rows_with_tie": int(tie.sum()),
        "differences_outside_ties": int((~same & ~tie).sum()),
        "max_proba_difference": round(float(np.abs(p_s - p_l).max()), 4),
        "scratch_seconds": round(t_s, 2),
        "sklearn_seconds": round(t_l, 2),
    })

table = pd.DataFrame(rows)
print(f"Fit rows: {len(X_fit)}, validation rows: {len(X_val)}")
print(table.to_string(index=False))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(RESULTS_DIR / "knn_verification.csv", index=False)
print(f"\nSaved: {RESULTS_DIR / 'knn_verification.csv'}")