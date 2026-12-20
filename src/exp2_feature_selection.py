from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from src.load_data import load_dataset
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset

SEED = 42
RESULTS_DIR = Path("results/tables")
DERIVED = ["t", "e", "b", "v", "n", "branchCount"]


def keep_columns(X, columns):
    return X[columns]


def build(variant, classifier, all_columns):
    steps = []
    if variant == "redundancy-pruned (15)":
        kept = [c for c in all_columns if c not in DERIVED]
        steps.append(("subset", FunctionTransformer(keep_columns, kw_args={"columns": kept})))
    steps.append(("imputer", SimpleImputer(strategy="median")))
    steps.append(("scaler", StandardScaler()))
    if variant == "mutual information top 10":
        scorer = partial(mutual_info_classif, random_state=SEED)
        steps.append(("select", SelectKBest(scorer, k=10)))
    if variant == "PCA (95% variance)":
        steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
    steps.append(("clf", classifier))
    return Pipeline(steps)


classifiers = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                            random_state=SEED, n_jobs=-1),
    "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
}
variants = ["all 21 features", "redundancy-pruned (15)",
            "mutual information top 10", "PCA (95% variance)"]

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]
columns = list(X_train.columns)

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

rows = []
for model_name, clf in classifiers.items():
    for variant in variants:
        scores = cross_validate(build(variant, clf, columns), X_train, y_train,
                                groups=train_groups, cv=cv,
                                scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
                                return_estimator=True)
        if variant == "PCA (95% variance)":
            n_features = np.mean([e.named_steps["pca"].n_components_ for e in scores["estimator"]])
        elif variant == "mutual information top 10":
            n_features = 10
        elif variant == "redundancy-pruned (15)":
            n_features = 15
        else:
            n_features = 21
        rows.append({
            "model": model_name,
            "features": variant,
            "n_features": n_features,
            "val_roc_auc": scores["test_roc_auc"].mean(),
            "val_roc_auc_std": scores["test_roc_auc"].std(),
            "val_pr_auc": scores["test_pr_auc"].mean(),
        })
        print(f"done: {model_name} / {variant}")

table = pd.DataFrame(rows).round(4)
pd.set_option("display.width", 200)
print()
print(table.to_string(index=False))

full_fit = build("mutual information top 10", GaussianNB(), columns).fit(X_train, y_train)
mi_scores = pd.Series(full_fit.named_steps["select"].scores_, index=columns)
mi_table = mi_scores.sort_values(ascending=False).round(4).rename("mutual_information")
print("\nMutual information with the target (whole training set, for reporting only):")
print(mi_table.to_string())

pca_fit = build("PCA (95% variance)", GaussianNB(), columns).fit(X_train, y_train)
explained = pca_fit.named_steps["pca"].explained_variance_ratio_
print(f"\nPCA on the whole training set: {len(explained)} components keep "
      f"{explained.sum():.1%} of the variance; first component alone: {explained[0]:.1%}")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(RESULTS_DIR / "exp2_feature_selection.csv", index=False)
mi_table.to_csv(RESULTS_DIR / "exp2_mutual_information.csv")
print(f"\nSaved: {RESULTS_DIR / 'exp2_feature_selection.csv'}")
print(f"Saved: {RESULTS_DIR / 'exp2_mutual_information.csv'}")