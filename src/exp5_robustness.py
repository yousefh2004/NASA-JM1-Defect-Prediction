from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

from src.features import DERIVED_FEATURES
from src.load_data import load_dataset
from src.preprocess_data import prepare_features, split_dataset
from src.tuned_models import build_tuned_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
REPEATS = 5
MODEL_NAME = "Random Forest"
COST_FN = 5
COST_FP = 1
TABLES_DIR = Path("results/tables")
FIGURES_DIR = Path("results/figures")
SIZE_FEATURES = ["loc", "lOCode", "lOComment", "lOBlank", "locCodeAndComment",
                 "total_Op", "total_Opnd"]
HALSTEAD = ["n", "v", "l", "d", "i", "e", "b", "t", "lOCode",
            "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd"]

AUC_COLOR = "#257de0"
RECALL_COLOR = "#f47230"
FLAGGED_COLOR = "#00b894"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def score_copy(model, X_copy, y_true, threshold):
    scores = model.predict_proba(X_copy)[:, 1]
    predicted = scores >= threshold
    fn = int((~predicted & (y_true == 1)).sum())
    fp = int((predicted & (y_true == 0)).sum())
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "recall": predicted[y_true == 1].mean(),
        "precision": y_true[predicted].mean() if predicted.any() else 0.0,
        "flagged_share": predicted.mean(),
        "cost_per_module": (COST_FN * fn + COST_FP * fp) / len(y_true),
    }


def add_missing(X_copy, level, rng):
    mask = rng.random((len(X_copy), len(MODEL_FEATURES))) < level
    values = X_copy[MODEL_FEATURES].to_numpy(dtype=float, copy=True)
    values[mask] = np.nan
    X_copy[MODEL_FEATURES] = values
    return X_copy


def add_noise(X_copy, level, rng):
    values = X_copy[MODEL_FEATURES].to_numpy(dtype=float, copy=True)
    noise = 1 + rng.normal(0, level, values.shape)
    X_copy[MODEL_FEATURES] = np.clip(values * noise, 0, None)
    return X_copy


def scale_size(X_copy, level, rng):
    X_copy[SIZE_FEATURES] = X_copy[SIZE_FEATURES] * level
    return X_copy


def zero_halstead(X_copy, level, rng):
    rows = rng.random(len(X_copy)) < level
    X_copy.loc[rows, HALSTEAD] = 0
    return X_copy


PERTURBATIONS = [
    ("Missing values", "share of cells set to missing", add_missing,
     [0, 0.05, 0.1, 0.2, 0.3, 0.5], True),
    ("Measurement noise", "noise level (std of multiplicative noise)", add_noise,
     [0, 0.05, 0.1, 0.2, 0.3, 0.5], True),
    ("Size shift", "factor applied to line and token counts", scale_size,
     [0.5, 0.75, 1, 1.25, 1.5, 2], False),
    ("Halstead extraction failure", "share of modules with Halstead metrics set to 0",
     zero_halstead, [0, 0.1, 0.2, 0.3, 0.5, 1], True),
]

df = load_dataset()
X, y = prepare_features(df)
X_train, X_test, y_train, y_test = split_dataset(X, y)
y_true = y_test.to_numpy()
MODEL_FEATURES = [c for c in X.columns if c not in DERIVED_FEATURES]

thresholds = pd.read_csv(TABLES_DIR / "exp4a_thresholds.csv")
chosen = thresholds[(thresholds["model"] == MODEL_NAME) & (thresholds["rule"] == "cost-optimal")]
THRESHOLD = float(chosen["threshold"].iloc[0])

model, _ = build_tuned_model(MODEL_NAME)
model.fit(X_train, y_train)
clean = score_copy(model, X_test.copy(), y_true, THRESHOLD)

rows = []
for name, label, perturb, levels, random in PERTURBATIONS:
    for level in levels:
        repeats = REPEATS if random and level > 0 else 1
        results = []
        for repeat in range(repeats):
            rng = np.random.default_rng(SEED + repeat)
            X_copy = perturb(X_test.copy(), level, rng)
            results.append(score_copy(model, X_copy, y_true, THRESHOLD))
        mean = pd.DataFrame(results).mean()
        rows.append({"perturbation": name, "level": level, "repeats": repeats, **mean})
    print(f"done: {name}")

table = pd.DataFrame(rows)
table["auc_change"] = table["roc_auc"] - clean["roc_auc"]
metric_columns = ["roc_auc", "recall", "precision", "flagged_share", "cost_per_module",
                  "auc_change"]
table[metric_columns] = table[metric_columns].round(4)

single = []
for feature in MODEL_FEATURES:
    X_copy = X_test.copy()
    X_copy[feature] = np.nan
    result = score_copy(model, X_copy, y_true, THRESHOLD)
    single.append({"missing_feature": feature, **result,
                   "auc_change": result["roc_auc"] - clean["roc_auc"]})
single = pd.DataFrame(single).sort_values("auc_change")
single[metric_columns] = single[metric_columns].round(4)

pd.set_option("display.width", 220)
print(f"\nClean test set: ROC-AUC {clean['roc_auc']:.4f}  recall {clean['recall']:.4f}  "
      f"flagged {clean['flagged_share']:.4f}  cost/module {clean['cost_per_module']:.4f}\n")
print(table.drop(columns="repeats").to_string(index=False))
print("\nOne feature completely missing (replaced by the training median):")
print(single.head(6).to_string(index=False))

TABLES_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES_DIR / "exp5_robustness.csv", index=False)
single.to_csv(TABLES_DIR / "exp5_single_feature_missing.csv", index=False)

fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), dpi=150, sharey=True)
for ax, (name, label, _, _, _) in zip(axes, PERTURBATIONS):
    part = table[table["perturbation"] == name]
    x = np.arange(len(part))
    for column, color, style in [("roc_auc", AUC_COLOR, "-"),
                                 ("recall", RECALL_COLOR, "--"),
                                 ("flagged_share", FLAGGED_COLOR, ":")]:
        ax.plot(x, part[column].to_numpy(), style, color=color, linewidth=2, marker="o",
                markersize=5)
    clean_position = list(part["level"]).index(1 if name == "Size shift" else 0)
    ax.axvline(clean_position, color=AXIS, linewidth=1)
    ax.text(clean_position, 0.03, " clean", fontsize=8, color=INK_SECONDARY)
    ax.set_xticks(x, [f"{level:g}" for level in part["level"]])
    ax.set_ylim(0, 1.02)
    ax.set_title(name, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(label, fontsize=8, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
axes[0].set_ylabel("Score on perturbed test copy", fontsize=9, color=INK_SECONDARY)

handles = [Line2D([0], [0], color=AUC_COLOR, linestyle="-", linewidth=2, marker="o"),
           Line2D([0], [0], color=RECALL_COLOR, linestyle="--", linewidth=2, marker="o"),
           Line2D([0], [0], color=FLAGGED_COLOR, linestyle=":", linewidth=2, marker="o")]
fig.legend(handles, ["ROC-AUC", f"Recall at threshold {THRESHOLD:.3f}", "Share flagged"],
           loc="upper right", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
fig.suptitle(f"Robustness of the final {MODEL_NAME} on perturbed copies of the test set",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES_DIR / "exp5_robustness.png", facecolor="white")
print(f"\nSaved: {TABLES_DIR / 'exp5_robustness.csv'}")
print(f"Saved: {TABLES_DIR / 'exp5_single_feature_missing.csv'}")
print(f"Saved: {FIGURES_DIR / 'exp5_robustness.png'}")