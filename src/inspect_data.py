
from src.load_data import load_dataset


def inspect_dataset():
    df = load_dataset()

    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)

    print(f"Number of records: {df.shape[0]}")
    print(f"Number of features: {df.shape[1] - 1}")

    print("\n2. DATA TYPES")
    print(df.dtypes)

    print("\n3. MISSING VALUES")
    print(df.isnull().sum())
    print(f"Total missing values: {df.isnull().sum().sum()}")

    print("\n4. DUPLICATE RECORDS")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\n5. STATISTICAL SUMMARY")
    print(df.describe().T)

    print("\n6. TARGET DISTRIBUTION")
    print(df["defects"].value_counts())

    print("\nTarget percentages:")
    print(df["defects"].value_counts(normalize=True) * 100)

    print("\n7. DUPLICATE INVESTIGATION")

    feature_columns = df.columns.drop("defects").tolist()

    # Check duplicate feature combinations
    feature_duplicates = df.duplicated(
        subset=feature_columns,
        keep=False
    ).sum()

    # Check whether identical features have different labels
    label_counts = df.groupby(
        feature_columns,
        dropna=False
    )["defects"].nunique()

    conflicting_groups = (label_counts > 1).sum()

    print(f"Rows with duplicated features: {feature_duplicates}")
    print(f"Feature groups with conflicting labels: {conflicting_groups}")

    print("\n8. ROWS WITH MISSING VALUES")

    missing_rows = df[df.isnull().any(axis=1)]

    print(f"Number of affected rows: {len(missing_rows)}")
    print(missing_rows)


if __name__ == "__main__":
    inspect_dataset()
