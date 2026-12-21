from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from matplotlib.lines import Line2D

from src.features import build_pruned_pipeline
from src.load_data import load_dataset
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

CURVES = [
    {
        "model": "KNN",
        "estimator": KNeighborsClassifier(),
        "param": "n_neighbors",
        "values": [1, 3, 5, 9, 15, 25, 41, 61, 101, 201, 401, 801, 1601],
        "label": "k (number of neighbours, log scale)",
        "log_x": True,
        "regions": ("overfitting", "underfitting"),
    },
    {
        "model": "Decision Tree",
        "estimator": DecisionTreeClassifier(criterion="gini", class_weight="balanced",
                                            random_state=SEED),
        "param": "max_depth",
        "values": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25],
        "label": "max_depth",
        "log_x": False,
        "regions": ("underfitting", "overfitting"),
    },
    {
        "model": "Logistic Regression",
        "estimator": LogisticRegression(class_weight="balanced", max_iter=5000),
        "param": "alpha",
        "values": [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000],
        "label": "alpha (regularization strength, log scale)",
        "log_x": True,
        "regions": ("", "underfitting"),
    },
]

df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

rows = []
for curve in CURVES:
    train_scores, val_scores = validation_curve(
        build_pruned_pipeline(curve["estimator"]), X_train, y_train,
        groups=train_groups, param_name=f"clf__{curve['param']}",
        param_range=curve["values"], cv=cv, scoring="roc_auc", n_jobs=-1)
    for value, tr, va in zip(curve["values"], train_scores, val_scores):
        rows.append({
            "model": curve["model"],
            "parameter": curve["param"],
            "value": value,
            "train_roc_auc": tr.mean(),
            "train_std": tr.std(),
            "val_roc_auc": va.mean(),
            "val_std": va.std(),
            "gap": tr.mean() - va.mean(),
        })
    print(f"done: {curve['model']}")

table = pd.DataFrame(rows)
score_columns = ["train_roc_auc", "train_std", "val_roc_auc", "val_std", "gap"]
table[score_columns] = table[score_columns].round(4)
pd.set_option("display.width", 200)
print()
print(table.to_string(index=False))

print("\nBest validation value per model:")
for curve in CURVES:
    part = table[table["model"] == curve["model"]]
    best = part.loc[part["val_roc_auc"].idxmax()]
    print(f"  {curve['model']:<20} {curve['param']} = {best['value']:g}  "
          f"validation {best['val_roc_auc']:.4f}  train {best['train_roc_auc']:.4f}  "
          f"gap {best['gap']:.4f}")

TABLES_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES_DIR / "exp3_validation_curves.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
for ax, curve in zip(axes, CURVES):
    part = table[table["model"] == curve["model"]]
    x = part["value"].to_numpy(dtype=float)
    gap = part["gap"].to_numpy()
    label_at = int(np.argmax(gap))
    for kind, color, style in [("train", TRAIN_COLOR, "--"), ("val", VAL_COLOR, "-")]:
        mean = part[f"{kind}_roc_auc"].to_numpy()
        std = part[f"{kind}_std"].to_numpy()
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, mean, style, color=color, linewidth=2, marker="o", markersize=4)
        if gap[label_at] > 0.05:
            ax.annotate("Training" if kind == "train" else "Validation",
                        xy=(x[label_at], mean[label_at]),
                        xytext=(0, 9 if kind == "train" else -14), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    left, right = curve["regions"]
    ax.text(0.02, 0.03, left, transform=ax.transAxes, ha="left", fontsize=8,
            color=INK_SECONDARY, style="italic")
    ax.text(0.98, 0.03, right, transform=ax.transAxes, ha="right", fontsize=8,
            color=INK_SECONDARY, style="italic")
    best = part.loc[part["val_roc_auc"].idxmax()]
    ax.axvline(best["value"], color=INK_SECONDARY, linestyle=":", linewidth=1)
    ax.annotate(f"best {curve['param']} = {best['value']:g}\nvalidation {best['val_roc_auc']:.3f}",
                xy=(best["value"], 0.545), xytext=(5, 0), textcoords="offset points",
                fontsize=8, color=INK_SECONDARY)
    if curve["log_x"]:
        ax.set_xscale("log")
    ax.set_ylim(0.5, 1.02)
    ax.set_title(curve["model"], fontsize=11, color=INK, loc="left")
    ax.set_xlabel(curve["label"], fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("ROC-AUC", fontsize=9, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.margins(x=0.12)

legend_handles = [
    Line2D([0], [0], color=TRAIN_COLOR, linestyle="--", linewidth=2, marker="o", markersize=4),
    Line2D([0], [0], color=VAL_COLOR, linestyle="-", linewidth=2, marker="o", markersize=4),
]
fig.legend(legend_handles, ["Training", "Validation"], loc="upper right", ncol=2,
           frameon=False, fontsize=9, labelcolor=INK)
fig.suptitle("Training vs validation ROC-AUC (5-fold group CV, 15 features; band = ±1 std)",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "exp3_validation_curves.png", facecolor="white")
print(f"\nSaved: {TABLES_DIR / 'exp3_validation_curves.csv'}")
print(f"Saved: {FIGURES_DIR / 'exp3_validation_curves.png'}")