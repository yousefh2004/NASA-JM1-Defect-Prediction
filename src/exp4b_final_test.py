import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.load_data import load_dataset
from src.preprocess_data import prepare_features, split_dataset
from src.tuned_models import build_tuned_model, load_best_params

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
MODEL_NAME = "Random Forest"
COST_FN = 5
COST_FP = 1
N_BOOTSTRAP = 1000
TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")
MODELS_DIR = Path("models")
HALSTEAD = ["n", "v", "l", "d", "i", "e", "t", "lOCode",
            "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd"]

BLUE = "#257de0"
BLUE_LIGHT = "#cce3fd"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def evaluate(y_true, scores, threshold):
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
        "cost_per_module": (COST_FN * fn + COST_FP * fp) / len(y_true),
    }


def cost_of(y_true, scores, threshold):
    predicted = scores >= threshold
    fn = int((~predicted & (y_true == 1)).sum())
    fp = int((predicted & (y_true == 0)).sum())
    return COST_FN * fn + COST_FP * fp


thresholds = pd.read_csv(TABLES_DIR / "exp4a_thresholds.csv")
chosen = thresholds[(thresholds["model"] == MODEL_NAME) & (thresholds["rule"] == "cost-optimal")]
THRESHOLD = float(chosen["threshold"].iloc[0])

df = load_dataset()
X, y = prepare_features(df)
X_train, X_test, y_train, y_test = split_dataset(X, y)
y_true = y_test.to_numpy()

model, _ = build_tuned_model(MODEL_NAME)
model.fit(X_train, y_train)
scores = model.predict_proba(X_test)[:, 1]

rows = []
for label, threshold in [("chosen (validation)", THRESHOLD), ("default 0.5", 0.5)]:
    rows.append({"rule": label, "threshold": threshold, **evaluate(y_true, scores, threshold)})
rows.append({"rule": "flag nothing", "threshold": np.inf, **evaluate(y_true, scores, np.inf)})
rows.append({"rule": "flag everything", "threshold": -np.inf, **evaluate(y_true, scores, -np.inf)})
table = pd.DataFrame(rows)

roc_auc = roc_auc_score(y_true, scores)
pr_auc = average_precision_score(y_true, scores)
brier = brier_score_loss(y_true, scores)

rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOTSTRAP):
    sample = rng.integers(0, len(y_true), len(y_true))
    boot_true, boot_scores = y_true[sample], scores[sample]
    predicted = boot_scores >= THRESHOLD
    boot.append({
        "roc_auc": roc_auc_score(boot_true, boot_scores),
        "recall": predicted[boot_true == 1].mean(),
        "precision": boot_true[predicted].mean(),
        "cost_difference": cost_of(boot_true, boot_scores, THRESHOLD)
                           - cost_of(boot_true, boot_scores, 0.5),
    })
boot = pd.DataFrame(boot)
intervals = boot.quantile([0.025, 0.975])

pd.set_option("display.width", 220)
print(f"Final model: tuned {MODEL_NAME}, trained on {len(X_train)} modules, "
      f"threshold {THRESHOLD:.4f} (chosen on validation data)")
print(f"Test set: {len(y_true)} modules, {int(y_true.sum())} defective\n")
print(table.round(4).to_string(index=False))
print(f"\nROC-AUC {roc_auc:.4f}  (95% bootstrap CI {intervals['roc_auc'].iloc[0]:.4f}"
      f" to {intervals['roc_auc'].iloc[1]:.4f})")
print(f"Recall {table['recall'].iloc[0]:.4f}  (95% CI {intervals['recall'].iloc[0]:.4f}"
      f" to {intervals['recall'].iloc[1]:.4f})")
print(f"Precision {table['precision'].iloc[0]:.4f}  (95% CI {intervals['precision'].iloc[0]:.4f}"
      f" to {intervals['precision'].iloc[1]:.4f})")
print(f"PR-AUC {pr_auc:.4f}  (base rate {y_true.mean():.4f})")
print(f"Brier score {brier:.4f}")
print(f"Cost of chosen threshold minus cost of 0.5: "
      f"{table['cost'].iloc[0] - table['cost'].iloc[1]}  (95% CI "
      f"{intervals['cost_difference'].iloc[0]:.0f} to {intervals['cost_difference'].iloc[1]:.0f})")

predicted = (scores >= THRESHOLD).astype(int)
analysis = X_test.copy()
analysis["defects"] = y_true
analysis["score"] = scores
analysis["predicted"] = predicted
analysis["outcome"] = np.select(
    [(predicted == 1) & (y_true == 1), (predicted == 0) & (y_true == 1),
     (predicted == 1) & (y_true == 0)], ["TP", "FN", "FP"], "TN")
analysis["halstead_zero"] = (X_test[HALSTEAD].fillna(0) == 0).all(axis=1)

print("\nMedian size and complexity by outcome:")
profile = analysis.groupby("outcome").agg(
    modules=("score", "size"), median_loc=("loc", "median"),
    median_vg=("v(g)", "median"), median_score=("score", "median"))
print(profile.round(3).to_string())

print("\nHalstead-zero modules (Halstead metrics all 0) vs the rest:")
for flag, part in analysis.groupby("halstead_zero"):
    part_true = part["defects"].to_numpy()
    print(f"  {'Halstead-zero' if flag else 'normal':<14} modules {len(part):>5}  "
          f"defect rate {part_true.mean():.3f}  "
          f"ROC-AUC {roc_auc_score(part_true, part['score']):.4f}  "
          f"recall {part.loc[part['defects'] == 1, 'predicted'].mean():.4f}")

worst = analysis[analysis["outcome"] == "FN"].sort_values("score").head(10)
print("\nTen most confident misses (defective modules with the lowest scores):")
print(worst[["loc", "v(g)", "ev(g)", "uniq_Op", "uniq_Opnd", "halstead_zero", "score"]]
      .round(4).to_string())

TABLES_DIR.mkdir(parents=True, exist_ok=True)
table.round(4).to_csv(TABLES_DIR / "exp4b_test_results.csv", index=False)
analysis.to_csv(TABLES_DIR / "exp4b_test_predictions.csv", index_label="row")
summary = {
    "model": MODEL_NAME,
    "parameters": load_best_params()[MODEL_NAME],
    "threshold": THRESHOLD,
    "cost_fn": COST_FN,
    "cost_fp": COST_FP,
    "test_roc_auc": round(roc_auc, 4),
    "test_roc_auc_ci95": [round(v, 4) for v in intervals["roc_auc"]],
    "test_pr_auc": round(pr_auc, 4),
    "test_brier": round(brier, 4),
    "test_recall": round(float(table["recall"].iloc[0]), 4),
    "test_precision": round(float(table["precision"].iloc[0]), 4),
    "train_defect_rate": round(float(y_train.mean()), 4),
}
with open(TABLES_DIR / "exp4b_final_model.json", "w") as file:
    json.dump(summary, file, indent=2)
MODELS_DIR.mkdir(exist_ok=True)
joblib.dump(model, MODELS_DIR / "final_model.joblib")

fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150,
                         gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
matrix = np.array([[table["tn"].iloc[0], table["fp"].iloc[0]],
                   [table["fn"].iloc[0], table["tp"].iloc[0]]])
row_share = matrix / matrix.sum(axis=1, keepdims=True)
ax.imshow(row_share, vmin=0, vmax=1, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue", [BLUE_LIGHT, BLUE]))
names = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{names[i][j]}\n{matrix[i, j]}\n{row_share[i, j]:.1%} of row",
                ha="center", va="center", fontsize=10, color=INK)
ax.set_xticks([0, 1], ["Predicted clean", "Predicted defective"])
ax.set_yticks([0, 1], ["Actually clean", "Actually defective"])
ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_title(f"Test confusion matrix (threshold {THRESHOLD:.3f})", fontsize=11, color=INK,
             loc="left")

ax = axes[1]
observed, predicted_mean = calibration_curve(y_true, scores, n_bins=10, strategy="quantile")
ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1)
ax.text(0.62, 0.66, "perfect calibration", rotation=0, fontsize=8, color=INK_SECONDARY)
ax.plot(predicted_mean, observed, "-o", color=BLUE, linewidth=2, markersize=6,
        markeredgecolor="white", markeredgewidth=1.5)
ax.axvline(THRESHOLD, color=INK_SECONDARY, linestyle=":", linewidth=1)
ax.text(THRESHOLD + 0.01, 0.93, f"threshold {THRESHOLD:.3f}", fontsize=8, color=INK_SECONDARY)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Model score (mean per bin)", fontsize=9, color=INK_SECONDARY)
ax.set_ylabel("Observed share of defective modules", fontsize=9, color=INK_SECONDARY)
ax.set_title(f"Reliability on the test set (Brier {brier:.3f})", fontsize=11, color=INK,
             loc="left")
ax.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_color(AXIS)
ax.tick_params(colors=INK_SECONDARY, labelsize=8)

fig.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "exp4b_test_evaluation.png", facecolor="white")
print(f"\nSaved: {TABLES_DIR / 'exp4b_test_results.csv'}")
print(f"Saved: {TABLES_DIR / 'exp4b_test_predictions.csv'}")
print(f"Saved: {TABLES_DIR / 'exp4b_final_model.json'}")
print(f"Saved: {MODELS_DIR / 'final_model.joblib'} (not tracked by Git)")
print(f"Saved: {FIGURES_DIR / 'exp4b_test_evaluation.png'}")