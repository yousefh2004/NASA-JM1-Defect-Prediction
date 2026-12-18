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

