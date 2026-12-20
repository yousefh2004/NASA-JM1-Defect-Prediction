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

## 3. Feature Distribution Analysis

We analyzed the numerical distributions of all 21 features using descriptive statistics and skewness.

### Results

All 21 features showed positive skewness, indicating that their distributions are concentrated toward lower values with longer tails toward higher values.

The highest skewness values were observed in:

- `e`: 46.21
- `t`: 46.21
- `locCodeAndComment`: 22.31
- `iv(g)`: 21.48
- `lOCode`: 17.63

Several features also contained a considerable percentage of zero values. For example, `locCodeAndComment` had approximately 87.97% zero values, while `lOComment` had 66.90%.

### Observations

The mean was noticeably higher than the median for many features, supporting the presence of right-skewed distributions.

The results also showed that some features contain many zero values, which should be considered when selecting suitable preprocessing techniques.

### Decision

No transformations or modifications were applied to the dataset. The distribution characteristics will be considered when comparing preprocessing approaches during model development.

## 4. Correlation Analysis

We used Pearson and Spearman correlation methods to examine relationships between the numerical features and the target variable.

### Strong Correlations Between Features

Several feature pairs showed very strong positive correlations:

- `e` and `t`: 1.000
- `v` and `b`: 0.9997
- `n` and `total_Op`: 0.9957
- `n` and `total_Opnd`: 0.9895
- `v(g)` and `branchCount`: 0.9720

These results indicate that some features may contain overlapping information.

### Correlation with the Target

The strongest Pearson correlations with `defects` were:

- `loc`: 0.2454
- `branchCount`: 0.2228
- `uniq_Opnd`: 0.2120
- `v(g)`: 0.2086
- `n`: 0.2041

No individual feature showed a particularly strong linear correlation with the target.

### Observations

The results showed substantial correlations among several software metrics. Pearson and Spearman values were also different for some feature pairs, suggesting that not all relationships are strictly linear.

### Decision

No features were removed. All features will be retained for now, and the effect of feature selection will be evaluated later through model comparison.

## 5. Data Preprocessing and Train-Test Split

Started preparing the dataset for machine learning experiments and investigating potential data leakage caused by repeated feature patterns.

### 5.1 Initial Preprocessing

A reusable scikit-learn preprocessing pipeline was created using:

- `SimpleImputer(strategy="median")` to handle missing numerical values.
- `StandardScaler()` to standardize numerical features.

The pipeline is fitted on the training data only. The fitted pipeline is then used to transform both training and testing data.

After preprocessing:

- Training data contains 8,708 records and 21 features.
- Testing data contains 2,177 records and 21 features.
- No missing values remain in either processed subset.
- All 21 features are retained.

### 5.2 Initial Stratified Split and Leakage Investigation

An initial stratified 80/20 split was performed using `train_test_split`.

A subsequent investigation identified repeated feature groups appearing in both training and testing sets:

- Overlapping feature groups: 299
- Test records belonging to overlapping groups: 501
- Percentage of test records with training overlap: 23.01%

This indicated a potential data leakage problem because records with identical feature values could appear in both subsets.

### 5.3 Group-Aware Train-Test Split

To address this issue, the splitting strategy was changed to `StratifiedGroupKFold` with:

- `n_splits=5`
- `shuffle=True`
- `random_state=42`

Feature groups were created using identical input feature values. Each group was kept entirely within either the training or testing subset.

The first fold was selected as the fixed holdout split.

**Final split results:**

| Split | Records | Class 0 | Class 1 |
|---|---:|---:|---:|
| Training | 8,708 | 80.65% | 19.35% |
| Testing | 2,177 | 80.66% | 19.34% |

The split preserved approximately the original class distribution while maintaining an 80/20 division.

### 5.4 Final Leakage Check

The updated split was evaluated by comparing feature groups across the training and testing subsets.

Results:

- Unique feature groups in training: 7,068
- Unique feature groups in testing: 1,756
- Overlapping feature groups: 0
- Training records belonging to overlapping groups: 0
- Testing records belonging to overlapping groups: 0
- Test records with training overlap: 0%

The group-aware split successfully eliminated overlap between identical feature groups in the training and testing sets.

### 5.5 Conflicting Labels

The investigation also identified 88 feature groups containing identical feature values but different target labels.

These groups were retained rather than removed. The group-aware split ensures that each such group stays within a single subset.

In the selected split:

- 69 conflicting groups were assigned to training.
- 19 conflicting groups were assigned to testing.
- 641 training records belonged to conflicting groups.
- 248 testing records belonged to conflicting groups.

This remains a limitation of the dataset because identical input features can have different defect labels.

### Decision

The group-aware stratified split was selected as the final holdout strategy because it prevents identical feature groups from appearing in both training and testing data while maintaining a similar class distribution.

No records or features were removed during this stage. The test set will remain reserved for final model evaluation and will not be used for model selection or hyperparameter tuning.




## 6. KNN Implemented from Scratch

### Implementation
`src/knn_scratch.py` implements KNN with NumPy only: Euclidean distance, the k nearest
training rows (stable sort), defect probability = share of defective neighbours,
prediction = defective if that share is above 0.5.

### Verification against scikit-learn
Same inputs for both: the training set was split once more with StratifiedGroupKFold
(seed 42) into 6,966 fit rows and 1,742 validation rows; median imputation and
standard scaling were fitted on the fit rows only. The test set was not used.
scikit-learn used `KNeighborsClassifier(algorithm="brute")`.

| k | Same prediction | Rows with distance tie | Differences outside ties | Max probability difference |
|---|---:|---:|---:|---:|
| 1 | 99.25% | 200 | 0 | 1.0000 |
| 3 | 99.14% | 373 | 0 | 1.0000 |
| 5 | 99.25% | 372 | 0 | 0.8000 |
| 15 | 100.00% | 379 | 0 | 0.2000 |
| 51 | 100.00% | 417 | 0 | 0.0588 |

### Observations
- Every disagreement occurs where the k-th and (k+1)-th neighbours are at exactly the
  same distance. Duplicate modules remain inside the training set, so such ties are
  common; each implementation picks a different but equally valid neighbour.
- Outside ties, the two implementations agree on every row, so the implementation is correct.
- The scratch version is about 60–180x slower (Python loop vs compiled code).

### Decision
The scratch KNN is verified. scikit-learn's KNN will be used in the larger experiments
for speed; the scratch version is kept for verification and manual tracing
(`src/trace_knn.py`).

