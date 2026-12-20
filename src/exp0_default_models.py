from pathlib import Path

import pandas as pd
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from src.load_data import load_dataset
from src.models import SEED, build_pipeline, get_classifiers
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset

RESULTS_DIR = Path("results/tables")

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

rows = []
for name, clf in get_classifiers().items():
    print(f"Running: {name}")
    scores = cross_validate(build_pipeline(clf), X_train, y_train, groups=train_groups,
                            cv=cv, scoring=scoring, return_train_score=True)
    row = {"model": name}
    for metric in scoring:
        row[f"val_{metric}"] = scores[f"test_{metric}"].mean()
    row["val_roc_auc_std"] = scores["test_roc_auc"].std()
    row["train_roc_auc"] = scores["train_roc_auc"].mean()
    row["auc_gap"] = row["train_roc_auc"] - row["val_roc_auc"]
    rows.append(row)

table = pd.DataFrame(rows).round(4)
pd.set_option("display.width", 250)
print()
print(table.to_string(index=False))
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(RESULTS_DIR / "exp0_default_models.csv", index=False)
print(f"\nSaved: {RESULTS_DIR / 'exp0_default_models.csv'}")