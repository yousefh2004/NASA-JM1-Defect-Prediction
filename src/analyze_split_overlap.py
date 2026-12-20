
from collections import Counter, defaultdict

import pandas as pd

from src.load_data import load_dataset
from src.preprocess_data import prepare_features, split_dataset


def create_feature_keys(X):
    keys = []

    for row in X.itertuples(index=False, name=None):
        key = tuple(
            None if pd.isna(value) else float(value)
            for value in row
        )
        keys.append(key)

    return keys


def analyze_split_overlap():
    df = load_dataset()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    train_keys = create_feature_keys(X_train)
    test_keys = create_feature_keys(X_test)
    all_keys = create_feature_keys(X)

    train_counts = Counter(train_keys)
    test_counts = Counter(test_keys)

    train_groups = set(train_keys)
    test_groups = set(test_keys)

    overlapping_groups = train_groups.intersection(test_groups)

    overlapping_test_records = sum(
        test_counts[key] for key in overlapping_groups
    )

    overlapping_train_records = sum(
        train_counts[key] for key in overlapping_groups
    )

    group_labels = defaultdict(set)

    for key, label in zip(all_keys, y):
        group_labels[key].add(label)

    conflicting_groups = {
        key for key, labels in group_labels.items()
        if len(labels) > 1
    }

    overlapping_conflicting_groups = (
        overlapping_groups.intersection(conflicting_groups)
    )

    test_records_in_conflicting_groups = sum(
        test_counts[key]
        for key in overlapping_conflicting_groups
    )

    overlap_percentage = (
        overlapping_test_records / len(X_test)
    ) * 100

    print("=" * 60)
    print("TRAIN-TEST FEATURE OVERLAP ANALYSIS")
    print("=" * 60)

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print(f"\nUnique feature groups in training: {len(train_groups)}")
    print(f"Unique feature groups in testing: {len(test_groups)}")

    print(f"\nOverlapping feature groups: {len(overlapping_groups)}")

    print(
        "Training records belonging to overlapping groups:",
        overlapping_train_records
    )

    print(
        "Testing records belonging to overlapping groups:",
        overlapping_test_records
    )

    print(
        f"Percentage of test records with training overlap: "
        f"{overlap_percentage:.2f}%"
    )

    print("\nConflicting label analysis:")

    print(f"Total conflicting feature groups: {len(conflicting_groups)}")

    print(
        "Overlapping groups with conflicting labels:",
        len(overlapping_conflicting_groups)
    )

    print(
        "Test records in overlapping conflicting groups:",
        test_records_in_conflicting_groups
    )


if __name__ == "__main__":
    analyze_split_overlap()
