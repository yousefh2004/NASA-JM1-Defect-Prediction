from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src.load_data import load_dataset
from src.preprocess_data import create_feature_groups, prepare_features, split_dataset
from src.tuned_models import BASE_MODELS, build_tuned_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
COST_FN = 5
COST_FP = 1
TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")

COLORS = {
    "Random Forest": "#257de0",
    "SVM": "#f47230",
    "KNN": "#00b894",
    "Logistic Regression": "#f2a600",
}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def cost_curve(y_true, scores):
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_true = y_true[order]
    true_positives = np.cumsum(sorted_true)
    false_positives = np.cumsum(1 - sorted_true)
    last_of_value = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    thresholds = sorted_scores[last_of_value]
    tp = true_positives[last_of_value]
    fp = false_positives[last_of_value]
    fn = y_true.sum() - tp
    flagged = (tp + fp) / len(y_true)
    cost = COST_FN * fn + COST_FP * fp
    flag_none_cost = COST_FN * y_true.sum()
    thresholds = np.r_[np.inf, thresholds]
    flagged = np.r_[0.0, flagged]
    cost = np.r_[flag_none_cost, cost]
    return thresholds, flagged, cost


def metrics_at(y_true, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    return {
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted),
        "f1": f1_score(y_true, predicted),
        "flagged_share": predicted.mean(),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "cost": COST_FN * fn + COST_FP * fp,
    }


df = load_dataset()
X, y = prepare_features(df)
groups = create_feature_groups(X)
X_train, X_test, y_train, y_test = split_dataset(X, y)
train_groups = groups[X_train.index]
y_true = y_train.to_numpy()

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

n_modules = len(y_true)
flag_none = COST_FN * y_true.sum()
flag_all = COST_FP * (n_modules - y_true.sum())

rows = []
curves = {}
oof = pd.DataFrame({"row": X_train.index, "defects": y_true})
for name in BASE_MODELS:
    model, score_method = build_tuned_model(name)
    scores = cross_val_predict(model, X_train, y_train, groups=train_groups, cv=cv,
                               method=score_method, n_jobs=-1)
    if scores.ndim == 2:
        scores = scores[:, 1]
    oof[name] = scores
    thresholds, flagged, cost = cost_curve(y_true, scores)
    best = int(np.argmin(cost))
    curves[name] = (flagged, cost, best)
    default_threshold = 0.0 if score_method == "decision_function" else 0.5
    for label, threshold in [("default", default_threshold), ("cost-optimal", thresholds[best])]:
        rows.append({
            "model": name,
            "score": score_method,
            "rule": label,
            "threshold": threshold,
            "roc_auc": roc_auc_score(y_true, scores),
            "pr_auc": average_precision_score(y_true, scores),
            **metrics_at(y_true, scores, threshold),
        })
    print(f"done: {name}")

table = pd.DataFrame(rows)
table["cost_per_module"] = table["cost"] / n_modules
round_columns = ["threshold", "roc_auc", "pr_auc", "precision", "recall", "f1",
                 "flagged_share", "cost_per_module"]
table[round_columns] = table[round_columns].round(4)
pd.set_option("display.width", 240)
print()
print(table.drop(columns=["score", "tn"]).to_string(index=False))
print(f"\nReference costs on {n_modules} training modules (FN = {COST_FN}, FP = {COST_FP}):")
print(f"  flag nothing: {flag_none}  ({flag_none / n_modules:.4f} per module)")
print(f"  flag everything: {flag_all}  ({flag_all / n_modules:.4f} per module)")

optimal = table[table["rule"] == "cost-optimal"].sort_values("cost")
winner = optimal.iloc[0]
print(f"\nLowest validation cost: {winner['model']}  threshold {winner['threshold']:.4f}  "
      f"cost {winner['cost']}  recall {winner['recall']:.4f}  precision {winner['precision']:.4f}")

TABLES_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES_DIR / "exp4a_thresholds.csv", index=False)
oof.to_csv(TABLES_DIR / "exp4a_oof_scores.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
ax = axes[0]
for name in BASE_MODELS:
    fpr, tpr, _ = roc_curve(y_true, oof[name])
    auc = roc_auc_score(y_true, oof[name])
    ax.plot(fpr, tpr, color=COLORS[name], linewidth=2, label=f"{name} (AUC {auc:.3f})")
ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1, label="Chance (AUC 0.500)")
ax.set_xlabel("False positive rate", fontsize=9, color=INK_SECONDARY)
ax.set_ylabel("True positive rate (recall)", fontsize=9, color=INK_SECONDARY)
ax.set_title("ROC curves (out-of-fold, training set)", fontsize=11, color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)

ax = axes[1]
for name in BASE_MODELS:
    flagged, cost, best = curves[name]
    ax.plot(flagged * 100, cost / n_modules, color=COLORS[name], linewidth=2, label=name)
    ax.plot(flagged[best] * 100, cost[best] / n_modules, "o", color=COLORS[name],
            markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=5)
ax.axhline(flag_none / n_modules, color=INK_SECONDARY, linestyle=":", linewidth=1)
ax.text(50, flag_none / n_modules + 0.008, "flag nothing", ha="center", fontsize=8,
        color=INK_SECONDARY)
ax.axhline(flag_all / n_modules, color=INK_SECONDARY, linestyle=":", linewidth=1)
ax.text(50, flag_all / n_modules + 0.008, "flag everything", ha="center", fontsize=8,
        color=INK_SECONDARY)
ax.set_xlabel("Modules flagged as defective (%)", fontsize=9, color=INK_SECONDARY)
ax.set_ylabel(f"Cost per module ({COST_FN}·FN + {COST_FP}·FP) / n", fontsize=9,
              color=INK_SECONDARY)
ax.set_title("Error cost vs share flagged (dot = cost-optimal threshold)", fontsize=11,
             color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)

for ax in axes:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)

fig.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "exp4a_roc_cost.png", facecolor="white")
print(f"\nSaved: {TABLES_DIR / 'exp4a_thresholds.csv'}")
print(f"Saved: {TABLES_DIR / 'exp4a_oof_scores.csv'}")
print(f"Saved: {FIGURES_DIR / 'exp4a_roc_cost.png'}")