import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.features import build_pruned_pipeline

SEED = 42
BEST_PARAMS_PATH = Path("results/tables/exp3b_best_params.json")

BASE_MODELS = {
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=SEED), "predict_proba"),
    "SVM": (SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
            "decision_function"),
    "KNN": (KNeighborsClassifier(), "predict_proba"),
    "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=5000),
                            "predict_proba"),
}


def load_best_params():
    with open(BEST_PARAMS_PATH) as file:
        return json.load(file)


def build_tuned_model(name):
    estimator, score_method = BASE_MODELS[name]
    estimator = estimator.set_params(**load_best_params()[name])
    return build_pruned_pipeline(estimator), score_method