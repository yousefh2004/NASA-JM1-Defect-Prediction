from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocess_data import create_preprocessing_pipeline

DERIVED_FEATURES = ["t", "e", "b", "v", "n", "branchCount"]


def drop_derived(X):
    return X.drop(columns=DERIVED_FEATURES)


def build_pruned_pipeline(classifier):
    return Pipeline([
        ("subset", FunctionTransformer(drop_derived)),
        ("prep", create_preprocessing_pipeline()),
        ("clf", classifier),
    ])