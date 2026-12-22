import numpy as np


class KNNScratch:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=int)
        return self

    def _nearest(self, x):
        distances = np.sqrt(((self.X_train_ - x) ** 2).sum(axis=1))
        nearest_idx = np.argsort(distances, kind="stable")[: self.n_neighbors]
        return nearest_idx, distances[nearest_idx]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        proba = np.zeros((len(X), 2))
        for i, x in enumerate(X):
            idx, _ = self._nearest(x)
            p_defect = self.y_train_[idx].mean()
            proba[i] = [1 - p_defect, p_defect]
        return proba

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)