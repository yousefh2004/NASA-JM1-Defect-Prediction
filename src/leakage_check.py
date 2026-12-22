from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from src.load_data import load_dataset
from src.models import build_pipeline, get_classifiers
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset
from src.tuned_models import build_tuned_model

SEED = 42
TABLES_DIR = Path("results/tables")

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]

duplicated_rows = pd.Series(train_groups).duplicated(keep=False).sum()
print(f"Training modules: {len(X_train)}; in a group of identical feature vectors: "
      f"{duplicated_rows} ({duplicated_rows / len(X_train):.1%})")

models = {
    "Random Forest (default, 21 features)": build_pipeline(get_classifiers()["Random Forest"]),
    "Random Forest (tuned, 15 features)": build_tuned_model("Random Forest")[0],
}
splitters = {
    "random folds": (StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), None),
    "group folds": (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED),
                    train_groups),
}

rows = []
for name, model in models.items():
    scores = {}
    for label, (cv, split_groups) in splitters.items():
        result = cross_validate(model, X_train, y_train, groups=split_groups, cv=cv,
                                scoring="roc_auc", n_jobs=-1)
        scores[label] = result["test_score"].mean()
    rows.append({
        "model": name,
        "random_folds_roc_auc": scores["random folds"],
        "group_folds_roc_auc": scores["group folds"],
        "optimism": scores["random folds"] - scores["group folds"],
    })
    print(f"done: {name}")

table = pd.DataFrame(rows).round(4)
print()
print(table.to_string(index=False))
TABLES_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES_DIR / "leakage_check.csv", index=False)
print(f"\nSaved: {TABLES_DIR / 'leakage_check.csv'}")
