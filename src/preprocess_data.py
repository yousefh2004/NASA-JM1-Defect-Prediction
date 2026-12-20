
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

from src.load_data import load_dataset


def create_preprocessing_pipeline():
    preprocessing_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    return preprocessing_pipeline


def prepare_features(df):
    X = df.drop(columns=["defects"])
    y = df["defects"].map({"false": 0, "true": 1})

    return X, y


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


def split_dataset(X, y):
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

    return X_train, X_test, y_train, y_test


def preprocess_data(X_train, X_test):
    preprocessing_pipeline = create_preprocessing_pipeline()

    X_train_processed = preprocessing_pipeline.fit_transform(X_train)
    X_test_processed = preprocessing_pipeline.transform(X_test)

    return X_train_processed, X_test_processed, preprocessing_pipeline


if __name__ == "__main__":
    df = load_dataset()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    X_train_processed, X_test_processed, pipeline = preprocess_data(
        X_train,
        X_test
    )

    print("Data preprocessing completed successfully!")

    print("\nDataset split:")
    print(f"Training records: {X_train.shape[0]}")
    print(f"Testing records: {X_test.shape[0]}")

    print("\nProcessed data shapes:")
    print(f"Training: {X_train_processed.shape}")
    print(f"Testing: {X_test_processed.shape}")

    print("\nMissing values:")
    print(
        "Training:",
        pd.DataFrame(X_train_processed).isnull().sum().sum()
    )
    print(
        "Testing:",
        pd.DataFrame(X_test_processed).isnull().sum().sum()
    )

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))
