# Data Dictionary — NASA JM1

## Source
- Dataset: JM1, NASA Metrics Data Program, distributed through the PROMISE Software
  Engineering Repository (donor: Tim Menzies, 2 December 2004).
- File used: `data/jm1.arff` (unchanged original).
- System: a real-time predictive ground system written in C.
- One record = one module (a C function). Features are static code metrics
  (McCabe 1976, Halstead 1977) extracted automatically from the source code.

## Size
- Records: 10,885
- Input features: 21 (all numeric)
- Target: 1 (`defects`)

## Target
| Value | Meaning | Encoded as | Records | Share |
|---|---|---:|---:|---:|
| `false` | no reported defect | 0 | 8,779 | 80.65% |
| `true` | one or more reported defects | 1 | 2,106 | 19.35% |

## Input features
Statistics are computed on all 10,885 records.

| Feature | Group | Meaning | Missing | Min | Median | Max | Zeros |
|---|---|---|---:|---:|---:|---:|---:|
| `loc` | McCabe | Lines of code (McCabe line-counting rules) | 0 | 1 | 23 | 3,442 | 0.0% |
| `v(g)` | McCabe | Cyclomatic complexity: number of linearly independent paths, v(G) = e - n + 2 | 0 | 1 | 3 | 470 | 0.0% |
| `ev(g)` | McCabe | Essential complexity: how unstructured the control flow is | 0 | 1 | 1 | 165 | 0.0% |
| `iv(g)` | McCabe | Design complexity: cyclomatic complexity of the reduced flowgraph (calls to other modules) | 0 | 1 | 2 | 402 | 0.0% |
| `n` | Halstead derived | Program length N = total operators + total operands | 0 | 0 | 49 | 8,441 | 12.2% |
| `v` | Halstead derived | Volume V = N * log2(unique operators + unique operands) | 0 | 0 | 217.13 | 80,843.08 | 12.4% |
| `l` | Halstead derived | Program level L = V* / V (smaller = harder to understand) | 0 | 0 | 0.08 | 1.30 | 12.7% |
| `d` | Halstead derived | Difficulty D = 1 / L | 0 | 0 | 9.09 | 418.20 | 12.6% |
| `i` | Halstead derived | Intelligence (intelligent content) I = L' * V | 0 | 0 | 21.93 | 569.78 | 12.6% |
| `e` | Halstead derived | Effort to write the module E = V * D | 0 | 0 | 2,031.02 | 31,079,782.27 | 12.6% |
| `b` | Halstead derived | Estimated number of delivered bugs B = V / 3000 | 0 | 0 | 0.07 | 26.95 | 16.0% |
| `t` | Halstead derived | Time to write the module T = E / 18 (seconds) | 0 | 0 | 112.83 | 1,726,654.57 | 12.6% |
| `lOCode` | Line count | Halstead count of lines of code | 0 | 0 | 13 | 2,824 | 12.3% |
| `lOComment` | Line count | Count of comment lines | 0 | 0 | 0 | 344 | 66.9% |
| `lOBlank` | Line count | Count of blank lines | 0 | 0 | 2 | 447 | 30.0% |
| `locCodeAndComment` | Line count | Count of lines containing both code and a comment | 0 | 0 | 0 | 108 | 88.0% |
| `uniq_Op` | Halstead base | Number of unique operators (mu1) | 5 | 0 | 11 | 411 | 12.2% |
| `uniq_Opnd` | Halstead base | Number of unique operands (mu2) | 5 | 0 | 11 | 1,026 | 12.6% |
| `total_Op` | Halstead base | Total occurrences of operators (N1) | 5 | 0 | 29 | 5,420 | 12.2% |
| `total_Opnd` | Halstead base | Total occurrences of operands (N2) | 5 | 0 | 19 | 3,021 | 12.6% |
| `branchCount` | Flow graph | Number of branches in the module's flow graph | 5 | 1 | 5 | 826 | 0.0% |

## Derived features (redundancy)
Several features are calculated from other features. Share of complete records where
each formula holds (small rounding tolerance):

| Formula | Records where it holds |
|---|---:|
| `t = e / 18` | 99.98% |
| `e = v * d` | 100.00% |
| `b = v / 3000` | 99.97% |
| `v = n * log2(uniq_Op + uniq_Opnd)` | 99.80% |
| `n = total_Op + total_Opnd` | 98.70% |
| `branchCount = 2 * v(g) - 1` | 94.04% |

These features carry almost no information beyond the features they are computed
from, which explains the near-perfect correlations found during EDA (e.g. `e`–`t` = 1.000).

## Differences between the file header and the actual data
- The header states "Missing attributes: none", but the data contains
  25 missing values in 5 records (columns: `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`).
- The header lists the class distribution as `false: 2106` and `true: 8779`; the data
  contains the reverse (`false` = 8,779, `true` = 2,106).
- The header names attribute 16 `lOCodeAndComment`; the data column is `locCodeAndComment`.

## Data quality: modules with all Halstead metrics equal to 0
- 1,333 records (12.2%) have every Halstead metric and `lOCode`
  equal to 0, although their `loc` has median 30 and maximum 1,129.
- A module with dozens of lines cannot have zero operators and operands, so these zeros
  most likely mean the metric extractor failed, not that the values are truly 0.
- Defect rate in these records: 24.4% (other records: 18.6%).
- They are kept unchanged for now; their effect is a candidate for later experiments
  and is listed as a data limitation.

## How the data is used in this project
- All 21 numeric features are model inputs; no feature is removed by default.
- Missing values: median imputation, fitted on training data only.
- Scaling: standardization (fitted on training data only) for distance-based models.
- Target: `false` → 0, `true` → 1.
- Duplicate feature vectors are kept, but each group of identical vectors is kept on one
  side of the train/test split (see the experiment log, section 5).
