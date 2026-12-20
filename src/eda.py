
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from load_data import load_dataset

SEED = 42
TEST_SIZE = 0.20
TARGET = "defects"

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

report = []                               


def say(text=""):
    print(text)
    report.append(str(text))


def section(title):
    say()
    say("=" * 70)
    say(title)
    say("=" * 70)



df = load_dataset()
df[TARGET] = (df[TARGET] == "true").astype(int)       # "true"/"false" -> 1/0
FEATURES = [c for c in df.columns if c != TARGET]


section("STAGE 1 - structural checks on the full dataset")

say(f"Rows: {len(df)},  input features: {len(FEATURES)}")
say(f"Features: {FEATURES}")


n_def = int(df[TARGET].sum())
say(f"\nDefective modules: {n_def} ({df[TARGET].mean():.1%})  |  "
    f"clean modules: {len(df) - n_def} ({1 - df[TARGET].mean():.1%})")
say("-> imbalanced: a model that always says 'clean' gets "
    f"{1 - df[TARGET].mean():.1%} accuracy and catches ZERO defects.")

na_per_col = df.isna().sum()
na_rows = df.isna().any(axis=1)
say(f"\nRows with missing values: {na_rows.sum()}")
say("Missing values per column (only columns that have some):")
say(na_per_col[na_per_col > 0].to_string() if na_per_col.any() else "  none")

dup_rows = df.duplicated()
say(f"\nExact duplicate rows (features + label): {dup_rows.sum()} "
    f"({dup_rows.mean():.1%} of the data)")

groups = df.groupby(FEATURES, dropna=False)[TARGET].agg(["nunique", "size"])
conflict = groups[groups["nunique"] > 1]
say(f"Feature combinations that appear with BOTH labels: {len(conflict)} "
    f"(covering {int(conflict['size'].sum())} rows)")
say("-> the same module measurements are labelled 'defect' and 'no defect'.")
say("   No model can be right on both, so these rows put a ceiling on accuracy.")

non_int_loc = df["loc"] % 1 != 0
say(f"\nRows where loc (lines of code) is NOT a whole number: {non_int_loc.sum()}")
say(df.loc[non_int_loc, ["loc", "v(g)", "n", "v", TARGET]].head().to_string())

all_ones = (df[FEATURES] == 1).all(axis=1)
say(f"\nRows where ALL {len(FEATURES)} metrics are exactly 1: {all_ones.sum()} "
    f"(defect rate among them: {df.loc[all_ones, TARGET].mean():.1%})")

neg = (df[FEATURES] < 0).sum()
say(f"Columns with negative values: {neg[neg > 0].to_dict() or 'none'}")


hidden = (df["n"] == 0) & (df["loc"] > 0)
say(f"\nRows with n = 0 (no operators/operands) but loc > 0: {hidden.sum()} "
    f"({hidden.mean():.1%}).  Their loc goes up to {df.loc[hidden, 'loc'].max():.0f} "
    f"and v(g) up to {df.loc[hidden, 'v(g)'].max():.0f}.")
say(f"   defect rate among them: {df.loc[hidden, TARGET].mean():.1%} "
    f"vs {df.loc[~hidden, TARGET].mean():.1%} for the rest")
say("-> these zeros are HIDDEN MISSING VALUES in all Halstead columns "
    "(n, v, l, d, i, e, b, t, uniq_*, total_*) and lOCode.")

clean_mask = ~na_rows & ~non_int_loc
dedup = df[clean_mask].drop_duplicates()
say(f"\nIf we drop NaN rows + impossible loc rows + exact duplicates: "
    f"{len(df)} -> {len(dedup)} rows, defect rate {dedup[TARGET].mean():.1%}")





#--------------------------------------
section("STAGE 2 - provisional cleaning and stratified split")
say("Provisional rules (the final rules are decided after this analysis):")
say("  1. drop rows with missing values")
say("  2. drop rows with impossible (non-integer) loc")
say("  3. drop exact duplicate rows BEFORE splitting")
say("     (otherwise copies of the same row can land in train AND test = leakage)")

data = dedup.reset_index(drop=True)
X, y = data[FEATURES], data[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
say(f"\nTrain: {len(X_tr)} rows ({y_tr.mean():.1%} defects)  |  "
    f"Test: {len(X_te)} rows ({y_te.mean():.1%} defects)")
say("From here on, ONLY the training part is analysed.")


raw = df[~na_rows]
Xr_tr, Xr_te, _, _ = train_test_split(raw[FEATURES], raw[TARGET], test_size=TEST_SIZE,
                                      stratify=raw[TARGET], random_state=SEED)
seen = set(map(tuple, Xr_tr.to_numpy()))
leaked = sum(tuple(r) in seen for r in Xr_te.to_numpy())
say(f"\n(For comparison) WITHOUT de-duplication, {leaked} of {len(Xr_te)} test rows "
    f"({leaked / len(Xr_te):.1%}) would have an identical copy in the training set.")

train = X_tr.assign(**{TARGET: y_tr.values})

# ---------------------------------
section("STAGE 3 - statistics on the TRAINING set only")


desc = X_tr.describe().T
desc["skewness"] = X_tr.skew()
desc.to_csv(TABLES / "eda_describe_train.csv")
say("Range and skewness of each feature (skew > 1 = long right tail):")
say(desc[["min", "50%", "max", "skewness"]].round(2).to_string())
very_skewed = desc.index[desc["skewness"] > 2].tolist()
say(f"\nStrongly skewed features (skew > 2): {very_skewed}")
say("-> most modules are small, a few are huge. A log transform (log1p) is worth testing.")
say(f"-> scales differ enormously: max of 'e' = {X_tr['e'].max():,.0f} "
    f"vs max of 'ev(g)' = {X_tr['ev(g)'].max():.0f}. Distance-based models need scaling.")


rows = []
for col in FEATURES:
    q1, q3 = X_tr[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((X_tr[col] < q1 - 1.5 * iqr) | (X_tr[col] > q3 + 1.5 * iqr)).sum())
    rows.append({"feature": col, "iqr_outliers": n_out, "pct": round(100 * n_out / len(X_tr), 1)})
outliers = pd.DataFrame(rows).sort_values("pct", ascending=False)
outliers.to_csv(TABLES / "eda_outliers_train.csv", index=False)
say("\nIQR outliers per feature (train):")
say(outliers.to_string(index=False))
say("-> in skewed data the IQR rule flags many real, large modules as 'outliers'.")
say("   Big modules are exactly where defects hide, so they should NOT be deleted.")

size_bins = pd.qcut(train["loc"], q=5, duplicates="drop")
rate = train.groupby(size_bins, observed=True)[TARGET].agg(["mean", "size"])
rate.columns = ["defect_rate", "modules"]
say("\nDefect rate by module size (loc quintiles, train):")
say(rate.round(3).to_string())

auc = {c: roc_auc_score(y_tr, X_tr[c]) for c in FEATURES}
auc = pd.Series(auc).apply(lambda a: max(a, 1 - a)).sort_values(ascending=False)
auc.round(3).to_frame("single_feature_auc").to_csv(TABLES / "eda_single_feature_auc.csv")
say("\nROC-AUC of each feature on its own (0.5 = useless, 1.0 = perfect):")
say(auc.round(3).to_string())
say("-> no single feature is near 1.0, so there is no obvious leaking feature;")
say("   but no feature is strong alone either: defects are hard to predict from size metrics.")

corr = X_tr.corr(method="spearman")      # Spearman: robust to skew and outliers
pairs = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(FEATURES)
         for b in FEATURES[i + 1:] if abs(corr.loc[a, b]) > 0.9]
say(f"\nFeature pairs with |Spearman r| > 0.9: {len(pairs)}")
for a, b, r in pairs[:15]:
    say(f"   {a:>18} ~ {b:<18} r = {r}")
say("-> many features are almost copies of each other (Halstead metrics are")
say("   computed from the same 4 counts). Feature selection / PCA should help.")







fig, ax = plt.subplots(figsize=(4.5, 3.2))
counts = df[TARGET].value_counts().sort_index()
ax.bar(["clean (0)", "defect (1)"], counts.values, color=["#7f8c8d", "#c0392b"])
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v}", ha="center", va="bottom")
ax.set_title("Class balance (full data)")
fig.tight_layout(); fig.savefig(FIGURES / "eda_class_balance.png", dpi=150); plt.close(fig)


key = ["loc", "v(g)", "v", "e"]
fig, axes = plt.subplots(2, 4, figsize=(14, 5.5))
for j, col in enumerate(key):
    for label, color in [(0, "#7f8c8d"), (1, "#c0392b")]:
        vals = train.loc[train[TARGET] == label, col]
        axes[0, j].hist(vals, bins=40, alpha=0.6, color=color, density=True)
        axes[1, j].hist(np.log1p(vals), bins=40, alpha=0.6, color=color, density=True,
                        label="defect" if label else "clean")
    axes[0, j].set_title(f"{col} (raw)")
    axes[1, j].set_title(f"log1p({col})")
axes[1, 0].legend()
fig.suptitle("Raw values are extremely skewed, the log transform spreads them out (train)")
fig.tight_layout(); fig.savefig(FIGURES / "eda_distributions.png", dpi=150); plt.close(fig)


fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=8)
ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=8)
fig.colorbar(im); ax.set_title("Spearman correlation between features (train)")
fig.tight_layout(); fig.savefig(FIGURES / "eda_correlation.png", dpi=150); plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(range(len(rate)), rate["defect_rate"], color="#c0392b")
ax.set_xticks(range(len(rate)), [str(i) for i in rate.index], rotation=20, fontsize=8)
ax.set_xlabel("loc (lines of code) quintile"); ax.set_ylabel("defect rate")
ax.set_title("Bigger modules are more often defective (train)")
fig.tight_layout(); fig.savefig(FIGURES / "eda_defect_rate_by_size.png", dpi=150); plt.close(fig)

(RESULTS / "eda_summary.txt").write_text("\n".join(report), encoding="utf-8")
say(f"\nSaved: {RESULTS / 'eda_summary.txt'}, figures in {FIGURES}, tables in {TABLES}")
