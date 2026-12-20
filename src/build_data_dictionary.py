from pathlib import Path

import numpy as np
import pandas as pd

from src.load_data import load_dataset

OUTPUT = Path("docs/data_dictionary.md")

FEATURES = [
    ("loc", "McCabe", "Lines of code (McCabe line-counting rules)"),
    ("v(g)", "McCabe", "Cyclomatic complexity: number of linearly independent paths, v(G) = e - n + 2"),
    ("ev(g)", "McCabe", "Essential complexity: how unstructured the control flow is"),
    ("iv(g)", "McCabe", "Design complexity: cyclomatic complexity of the reduced flowgraph (calls to other modules)"),
    ("n", "Halstead derived", "Program length N = total operators + total operands"),
    ("v", "Halstead derived", "Volume V = N * log2(unique operators + unique operands)"),
    ("l", "Halstead derived", "Program level L = V* / V (smaller = harder to understand)"),
    ("d", "Halstead derived", "Difficulty D = 1 / L"),
    ("i", "Halstead derived", "Intelligence (intelligent content) I = L' * V"),
    ("e", "Halstead derived", "Effort to write the module E = V * D"),
    ("b", "Halstead derived", "Estimated number of delivered bugs B = V / 3000"),
    ("t", "Halstead derived", "Time to write the module T = E / 18 (seconds)"),
    ("lOCode", "Line count", "Halstead count of lines of code"),
    ("lOComment", "Line count", "Count of comment lines"),
    ("lOBlank", "Line count", "Count of blank lines"),
    ("locCodeAndComment", "Line count", "Count of lines containing both code and a comment"),
    ("uniq_Op", "Halstead base", "Number of unique operators (mu1)"),
    ("uniq_Opnd", "Halstead base", "Number of unique operands (mu2)"),
    ("total_Op", "Halstead base", "Total occurrences of operators (N1)"),
    ("total_Opnd", "Halstead base", "Total occurrences of operands (N2)"),
    ("branchCount", "Flow graph", "Number of branches in the module's flow graph"),
]


def fmt(value):
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}"


def share_within(actual, expected, tolerance):
    return 100 * (np.abs(actual - expected) <= tolerance).mean()


df = load_dataset()
X = df.drop(columns=["defects"])
y = df["defects"]

feature_rows = []
for name, group, meaning in FEATURES:
    col = X[name]
    feature_rows.append(
        f"| `{name}` | {group} | {meaning} | {col.isna().sum()} | "
        f"{fmt(col.min())} | {fmt(col.median())} | {fmt(col.max())} | {100 * (col == 0).mean():.1f}% |"
    )

complete = X.dropna()
vocabulary = complete["uniq_Op"] + complete["uniq_Opnd"]
volume = complete["n"] * np.log2(vocabulary.where(vocabulary > 0)).fillna(0)
relations = [
    ("t = e / 18", share_within(complete["t"], complete["e"] / 18, 0.5)),
    ("e = v * d", share_within(complete["e"], complete["v"] * complete["d"], 0.01 * complete["e"] + 1)),
    ("b = v / 3000", share_within(complete["b"], complete["v"] / 3000, 0.01)),
    ("v = n * log2(uniq_Op + uniq_Opnd)", share_within(complete["v"], volume, 0.01 * complete["v"] + 0.5)),
    ("n = total_Op + total_Opnd", share_within(complete["n"], complete["total_Op"] + complete["total_Opnd"], 0.5)),
    ("branchCount = 2 * v(g) - 1", share_within(complete["branchCount"], 2 * complete["v(g)"] - 1, 0.5)),
]
relation_rows = [f"| `{formula}` | {share:.2f}% |" for formula, share in relations]

halstead = ["n", "v", "l", "d", "i", "e", "t", "lOCode",
            "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd"]
failed = (X[halstead].fillna(0) == 0).all(axis=1)
failed_loc = X.loc[failed, "loc"]
rate_failed = 100 * (y[failed] == "true").mean()
rate_other = 100 * (y[~failed] == "true").mean()

counts = y.value_counts()
missing_rows = int(X.isna().any(axis=1).sum())
missing_cols = [c for c in X.columns if X[c].isna().any()]

text = f"""# Data Dictionary — NASA JM1

## Source
- Dataset: JM1, NASA Metrics Data Program, distributed through the PROMISE Software
  Engineering Repository (donor: Tim Menzies, 2 December 2004).
- File used: `data/jm1.arff` (unchanged original).
- System: a real-time predictive ground system written in C.
- One record = one module (a C function). Features are static code metrics
  (McCabe 1976, Halstead 1977) extracted automatically from the source code.

## Size
- Records: {len(df):,}
- Input features: {X.shape[1]} (all numeric)
- Target: 1 (`defects`)

## Target
| Value | Meaning | Encoded as | Records | Share |
|---|---|---:|---:|---:|
| `false` | no reported defect | 0 | {counts['false']:,} | {100 * counts['false'] / len(df):.2f}% |
| `true` | one or more reported defects | 1 | {counts['true']:,} | {100 * counts['true'] / len(df):.2f}% |

## Input features
Statistics are computed on all {len(df):,} records.

| Feature | Group | Meaning | Missing | Min | Median | Max | Zeros |
|---|---|---|---:|---:|---:|---:|---:|
{chr(10).join(feature_rows)}

## Derived features (redundancy)
Several features are calculated from other features. Share of complete records where
each formula holds (small rounding tolerance):

| Formula | Records where it holds |
|---|---:|
{chr(10).join(relation_rows)}

These features carry almost no information beyond the features they are computed
from, which explains the near-perfect correlations found during EDA (e.g. `e`–`t` = 1.000).

## Differences between the file header and the actual data
- The header states "Missing attributes: none", but the data contains
  {int(X.isna().sum().sum())} missing values in {missing_rows} records (columns: {', '.join(f'`{c}`' for c in missing_cols)}).
- The header lists the class distribution as `false: 2106` and `true: 8779`; the data
  contains the reverse (`false` = {counts['false']:,}, `true` = {counts['true']:,}).
- The header names attribute 16 `lOCodeAndComment`; the data column is `locCodeAndComment`.

## Data quality: modules with all Halstead metrics equal to 0
- {failed.sum():,} records ({100 * failed.mean():.1f}%) have every Halstead metric and `lOCode`
  equal to 0, although their `loc` has median {fmt(failed_loc.median())} and maximum {fmt(failed_loc.max())}.
- A module with dozens of lines cannot have zero operators and operands, so these zeros
  most likely mean the metric extractor failed, not that the values are truly 0.
- Defect rate in these records: {rate_failed:.1f}% (other records: {rate_other:.1f}%).
- They are kept unchanged for now; their effect is a candidate for later experiments
  and is listed as a data limitation.

## How the data is used in this project
- All 21 numeric features are model inputs; no feature is removed by default.
- Missing values: median imputation, fitted on training data only.
- Scaling: standardization (fitted on training data only) for distance-based models.
- Target: `false` → 0, `true` → 1.
- Duplicate feature vectors are kept, but each group of identical vectors is kept on one
  side of the train/test split (see the experiment log, section 5).
"""

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(text, encoding="utf-8")
print(f"Saved: {OUTPUT}")
print(f"Features documented: {len(FEATURES)} | missing values: {int(X.isna().sum().sum())}")
print(f"Records with all Halstead metrics = 0: {failed.sum()} ({100 * failed.mean():.1f}%), "
      f"defect rate {rate_failed:.1f}% vs {rate_other:.1f}%")
for formula, share in relations:
    print(f"  {formula:<36} {share:6.2f}%")