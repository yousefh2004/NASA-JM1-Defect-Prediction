import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.knn_scratch import KNNScratch
from src.load_data import load_dataset
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset

SEED = 42
RESULTS_DIR = Path("results/tables")
VARIANTS = ["raw", "standard", "log + standard"]


def make_preprocessing(variant):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if variant == "log + standard":
        steps.append(("log", FunctionTransformer(np.log1p)))
    if variant in ("standard", "log + standard"):
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def get_scores(model, X):
    if isinstance(model, SVC):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


models = {
    "KNN scratch (k=5)": KNNScratch(n_neighbors=5),
    "KNN scikit-learn (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
    "Decision Tree (control)": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                      random_state=SEED),
}

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]

feature_std = X_train.std().sort_values()
print("Standard deviation of raw training features (smallest and largest):")
print(pd.concat([feature_std.head(3), feature_std.tail(3)]).round(3).to_string())
print(f"Largest / smallest std: {feature_std.iloc[-1] / feature_std.iloc[0]:,.0f}x\n")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X_train, y_train, train_groups))

rows = []
for model_name, model in models.items():
    for variant in VARIANTS:
        fold_scores = {"roc_auc": [], "pr_auc": [], "recall": [], "f1": []}
        start = time.perf_counter()
        for fit_idx, val_idx in folds:
            prep = make_preprocessing(variant)
            X_fit = prep.fit_transform(X_train.iloc[fit_idx])
            X_val = prep.transform(X_train.iloc[val_idx])
            y_fit = y_train.iloc[fit_idx].to_numpy()
            y_val = y_train.iloc[val_idx].to_numpy()

            clf = copy.deepcopy(model).fit(X_fit, y_fit)
            scores = get_scores(clf, X_val)
            predictions = clf.predict(X_val)

            fold_scores["roc_auc"].append(roc_auc_score(y_val, scores))
            fold_scores["pr_auc"].append(average_precision_score(y_val, scores))
            fold_scores["recall"].append(recall_score(y_val, predictions))
            fold_scores["f1"].append(f1_score(y_val, predictions))

        rows.append({
            "model": model_name,
            "features": variant,
            "val_roc_auc": np.mean(fold_scores["roc_auc"]),
            "val_roc_auc_std": np.std(fold_scores["roc_auc"]),
            "val_pr_auc": np.mean(fold_scores["pr_auc"]),
            "val_recall": np.mean(fold_scores["recall"]),
            "val_f1": np.mean(fold_scores["f1"]),
            "seconds": time.perf_counter() - start,
        })
        print(f"done: {model_name} / {variant}")

largest_8 = list(feature_std.index[-8:])
for name, columns in [("all 21 features", list(X_train.columns)),
                      ("only the 8 largest-scale features", largest_8)]:
    aucs = []
    for fit_idx, val_idx in folds:
        prep = make_preprocessing("raw")
        X_fit = prep.fit_transform(X_train.iloc[fit_idx][columns])
        X_val = prep.transform(X_train.iloc[val_idx][columns])
        clf = KNeighborsClassifier(n_neighbors=5).fit(X_fit, y_train.iloc[fit_idx])
        aucs.append(roc_auc_score(y_train.iloc[val_idx], clf.predict_proba(X_val)[:, 1]))
    rows.append({"model": "KNN scikit-learn (k=5)", "features": f"raw, {name}",
                 "val_roc_auc": np.mean(aucs), "val_roc_auc_std": np.std(aucs)})
print(f"\n8 largest-scale features: {largest_8}")

table = pd.DataFrame(rows).round(4)
pd.set_option("display.width", 200)
print()
print(table.to_string(index=False))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(RESULTS_DIR / "exp1_scaling.csv", index=False)
print(f"\nSaved: {RESULTS_DIR / 'exp1_scaling.csv'}")