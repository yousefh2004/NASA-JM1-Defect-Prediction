import sys

import numpy as np
import pandas as pd

from src.knn_scratch import KNNScratch

k = int(sys.argv[1]) if len(sys.argv) > 1 else 3

train = pd.DataFrame({
    "loc":    [10, 12, 15, 40, 45, 50, 80, 90],
    "v(g)":   [1,  2,  1,  5,  6,  4,  12, 15],
    "defect": [0,  0,  0,  0,  1,  1,  1,  1],
})
query = np.array([42, 5])

model = KNNScratch(n_neighbors=k).fit(train[["loc", "v(g)"]], train["defect"])
train["distance"] = np.sqrt(((train[["loc", "v(g)"]].to_numpy() - query) ** 2).sum(axis=1))

print(f"Query module: loc={query[0]}, v(g)={query[1]},  k={k}\n")
print(train.sort_values("distance", kind="stable").round(3).to_string())
p = model.predict_proba([query])[0, 1]
print(f"\nDefective neighbours: {round(p * k)} of {k}  ->  P(defect) = {p:.3f}")
print(f"Prediction: {'DEFECTIVE' if p > 0.5 else 'CLEAN'}")