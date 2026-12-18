# Experiment Log

## 1. Initial Data Inspection

**Dataset:** NASA JM1  

Started by loading the JM1 dataset and checking its basic structure and contents.

### Results

- Total records: 10,885
- Number of features: 21
- Target column: `defects`
- Missing values: 25
- Duplicate rows: 1,973

The missing values were found in five columns:

- `uniq_Op`
- `uniq_Opnd`
- `total_Op`
- `total_Opnd`
- `branchCount`

### Class Distribution

- False: 8,779 (80.65%)
- True: 2,106 (19.35%)

### Notes

The dataset contains missing values and a considerable number of duplicate rows. Some features also have very large maximum values compared to their median values.

No changes have been made to the original dataset so far.

## 2. Outlier Analysis

We used the Interquartile Range (IQR) method to identify potential outliers across the numerical features.

### Results

The analysis showed that the percentage of potential outliers varies across features. The highest percentages were found in:

- `t`: 14.51%
- `e`: 14.51%
- `lOComment`: 13.39%
- `ev(g)`: 12.60%
- `locCodeAndComment`: 12.03%

On the other hand, `uniq_Op` had the lowest percentage at approximately 0.84%.

### Observations

Some features contain a relatively high number of values outside the IQR boundaries. This does not necessarily mean these values are incorrect, as they may represent software modules with higher complexity or size.

The `locCodeAndComment` feature also has an IQR range of zero because its first and third quartiles are both zero.

### Decision

No outliers were removed or modified. Their effect will be considered during preprocessing and model comparison.