
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import StratifiedGroupKFold

from src.load_data import load_dataset
from src.preprocess_data import prepare_features


def create_feature_groups(X):
    feature_keys = [
        tuple(
            None if pd.isna(value) else float(value)
            for value in row
        )
        for row in X.itertuples(index=False, name=None)
    ]

    groups, _ = pd.factorize(pd.Series(feature_keys))

    return groups


def analyze_group_split():
    df = load_dataset()

    X, y = prepare_features(df)

    groups = create_feature_groups(X)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])

    overlapping_groups = train_groups.intersection(test_groups)

    group_labels = defaultdict(set)

    for group, label in zip(groups, y):
        group_labels[group].add(label)

    conflicting_groups = {
        group
        for group, labels in group_labels.items()
        if len(labels) > 1
    }

    train_conflicting_groups = train_groups.intersection(
        conflicting_groups
    )

    test_conflicting_groups = test_groups.intersection(
        conflicting_groups
    )

    train_conflicting_records = sum(
        1 for group in groups[train_indices]
        if group in conflicting_groups
    )

    test_conflicting_records = sum(
        1 for group in groups[test_indices]
        if group in conflicting_groups
    )

    print("=" * 60)
    print("STRATIFIED GROUP SPLIT ANALYSIS")
    print("=" * 60)

    print("\nDataset split:")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print("\nTarget distribution:")

    print("\nTraining:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting:")
    print(y_test.value_counts(normalize=True))

    print("\nFeature group analysis:")
    print(f"Training unique groups: {len(train_groups)}")
    print(f"Testing unique groups: {len(test_groups)}")
    print(f"Overlapping groups: {len(overlapping_groups)}")

    print("\nConflicting label analysis:")
    print(f"Total conflicting groups: {len(conflicting_groups)}")

    print(
        "Conflicting groups in training:",
        len(train_conflicting_groups)
    )

    print(
        "Conflicting groups in testing:",
        len(test_conflicting_groups)
    )

    print(
        "Training records in conflicting groups:",
        train_conflicting_records
    )

    print(
        "Testing records in conflicting groups:",
        test_conflicting_records
    )

    print("\nTest size percentage:")
    print(f"{len(X_test) / len(X) * 100:.2f}%")


if __name__ == "__main__":
    analyze_group_split()
