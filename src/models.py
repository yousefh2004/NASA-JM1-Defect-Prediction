from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocess_data import create_preprocessing_pipeline

SEED = 42


def get_classifiers():
    return {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Baseline (stratified)": DummyClassifier(strategy="stratified", random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(criterion="gini", class_weight="balanced",
                                                random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                random_state=SEED, n_jobs=-1),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "SVM": SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
    }


def build_pipeline(classifier):
    return Pipeline([
        ("prep", create_preprocessing_pipeline()),
        ("clf", classifier),
    ])