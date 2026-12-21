import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.features import build_pruned_pipeline
from src.load_data import load_dataset
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset

SEED = 42
TABLES_DIR = Path("results/tables")

SEARCHES = {
    "KNN": (
        KNeighborsClassifier(n_neighbors=5),
        {"n_neighbors": [25, 41, 61, 101, 151, 201, 301, 401],
         "weights": ["uniform", "distance"]},
    ),
    "Naive Bayes": (
        GaussianNB(),
        {"var_smoothing": [1e-9, 1e-5, 1e-3, 1e-2, 1e-1, 0.3, 1, 3, 10]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(criterion="gini", class_weight="balanced", random_state=SEED),
        {"max_depth": [2, 3, 4, 5, 6, 8],
         "min_samples_leaf": [1, 20, 50, 100, 200]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED),
        {"max_depth": [6, 10, 15, None],
         "min_samples_leaf": [1, 5, 20, 50],
         "max_features": ["sqrt", 0.5]},
    ),
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", max_iter=5000),
        {"alpha": [0.1, 1, 10, 30, 100]},
    ),
    "SVM": (
        SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        {"C": [0.3, 1, 3, 10, 30],
         "gamma": [0.001, 0.003, 0.01, 0.03, "scale"]},
    ),
}

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

rows = []
best_params = {}
all_results = []
for name, (estimator, grid) in SEARCHES.items():
    start = time.time()
    default = cross_validate(build_pruned_pipeline(estimator), X_train, y_train,
                             groups=train_groups, cv=cv, scoring="roc_auc", n_jobs=-1)
    param_grid = {f"clf__{key}": values for key, values in grid.items()}
    search = GridSearchCV(build_pruned_pipeline(estimator), param_grid, scoring="roc_auc",
                          cv=cv, n_jobs=-1, return_train_score=True, refit=False)
    search.fit(X_train, y_train, groups=train_groups)
    results = pd.DataFrame(search.cv_results_)
    best = results.loc[search.best_index_]
    params = {key.replace("clf__", ""): value for key, value in search.best_params_.items()}
    best_params[name] = params
    rows.append({
        "model": name,
        "combinations": len(results),
        "default_val_roc_auc": default["test_score"].mean(),
        "tuned_val_roc_auc": best["mean_test_score"],
        "tuned_val_std": best["std_test_score"],
        "tuned_train_roc_auc": best["mean_train_score"],
        "gap": best["mean_train_score"] - best["mean_test_score"],
        "improvement": best["mean_test_score"] - default["test_score"].mean(),
        "best_params": json.dumps(params),
    })
    for _, result in results.iterrows():
        all_results.append({
            "model": name,
            "params": json.dumps({key.replace("clf__", ""): value
                                  for key, value in result["params"].items()}),
            "val_roc_auc": result["mean_test_score"],
            "val_std": result["std_test_score"],
            "train_roc_auc": result["mean_train_score"],
            "rank": result["rank_test_score"],
        })
    print(f"done: {name} ({len(results)} combinations, {time.time() - start:.0f} s)")

table = pd.DataFrame(rows).sort_values("tuned_val_roc_auc", ascending=False)
score_columns = ["default_val_roc_auc", "tuned_val_roc_auc", "tuned_val_std",
                 "tuned_train_roc_auc", "gap", "improvement"]
table[score_columns] = table[score_columns].round(4)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 80)
print()
print(table.drop(columns="best_params").to_string(index=False))
print("\nBest parameters:")
for _, row in table.iterrows():
    print(f"  {row['model']:<20} {row['best_params']}")

details = pd.DataFrame(all_results)
details[["val_roc_auc", "val_std", "train_roc_auc"]] = details[
    ["val_roc_auc", "val_std", "train_roc_auc"]].round(4)

TABLES_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES_DIR / "exp3b_tuning_summary.csv", index=False)
details.to_csv(TABLES_DIR / "exp3b_tuning_all.csv", index=False)
with open(TABLES_DIR / "exp3b_best_params.json", "w") as file:
    json.dump(best_params, file, indent=2)
print(f"\nSaved: {TABLES_DIR / 'exp3b_tuning_summary.csv'}")
print(f"Saved: {TABLES_DIR / 'exp3b_tuning_all.csv'}")
print(f"Saved: {TABLES_DIR / 'exp3b_best_params.json'}")