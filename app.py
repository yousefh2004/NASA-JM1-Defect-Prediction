import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import DERIVED_FEATURES
from src.load_data import load_dataset
from src.preprocess_data import prepare_features, split_dataset
from src.tuned_models import build_tuned_model

MODEL_PATH = Path("models/final_model.joblib")
SUMMARY_PATH = Path("results/tables/exp4b_final_model.json")
OOF_PATH = Path("results/tables/exp4a_oof_scores.csv")
SCORE_WINDOW = 0.05
SMALL_MODULE_LOC = 15

FEATURE_GROUPS = {
    "Size (lines)": {
        "loc": "Lines of code",
        "lOCode": "Lines of code only",
        "lOComment": "Comment lines",
        "lOBlank": "Blank lines",
        "locCodeAndComment": "Lines with code and comment",
    },
    "Complexity (McCabe)": {
        "v(g)": "Cyclomatic complexity v(g)",
        "ev(g)": "Essential complexity ev(g)",
        "iv(g)": "Design complexity iv(g)",
    },
    "Halstead": {
        "uniq_Op": "Unique operators",
        "uniq_Opnd": "Unique operands",
        "total_Op": "Total operators",
        "total_Opnd": "Total operands",
        "l": "Program level l",
        "d": "Difficulty d",
        "i": "Intelligence i",
    },
}
HALSTEAD_INPUTS = ["uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd", "l", "d", "i"]
RATIO_FEATURES = ["l", "d", "i"]

st.set_page_config(page_title="JM1 defect risk screening", page_icon=":material/bug_report:")


@st.cache_data
def load_training_data():
    X, y = prepare_features(load_dataset())
    X_train, _, y_train, _ = split_dataset(X, y)
    return X_train, y_train


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    X_train, y_train = load_training_data()
    model, _ = build_tuned_model("Random Forest")
    model.fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


@st.cache_data
def load_reference():
    with open(SUMMARY_PATH) as file:
        summary = json.load(file)
    oof = pd.read_csv(OOF_PATH)[["defects", "Random Forest"]]
    oof.columns = ["defects", "score"]
    return summary, oof


st.title("Software defect risk screening")
st.caption("Random Forest trained on the NASA JM1 dataset (C modules of a ground system). "
           "Enter the static code metrics of one module to see whether it should be "
           "prioritised for review.")

X_train, y_train = load_training_data()
summary, oof = load_reference()
model = load_model()
threshold = summary["threshold"]
medians = X_train.median()

with st.form("metrics"):
    columns = st.columns(3)
    values = {}
    for column, (group, features) in zip(columns, FEATURE_GROUPS.items()):
        with column:
            st.subheader(group)
            for feature, label in features.items():
                ratio = feature in RATIO_FEATURES
                values[feature] = st.number_input(
                    label,
                    min_value=0.0,
                    value=float(medians[feature]),
                    step=0.01 if ratio else 1.0,
                    format="%.2f" if ratio else "%.0f",
                    key=f"input_{feature}",
                )
    submitted = st.form_submit_button("Assess module", icon=":material/search:",
                                      type="primary")

if not submitted:
    st.info("The form starts with the median module of the training data. Change the values "
            "and select **Assess module**.", icon=":material/info:")
    st.stop()

module = pd.DataFrame([{column: values.get(column, np.nan) for column in X_train.columns}])
score = float(model.predict_proba(module)[0, 1])
flagged = score >= threshold

near = oof[(oof["score"] - score).abs() <= SCORE_WINDOW]
share_lower = (oof["score"] < score).mean()

st.header("Result")
with st.container(horizontal=True):
    st.metric("Risk score", f"{score:.3f}", border=True, height="stretch",
              help="Ranking score between 0 and 1. It is not a probability.")
    st.metric("Decision threshold", f"{threshold:.3f}", border=True, height="stretch",
              help="Chosen on validation data to minimise 5 x missed defects + 1 x false alarm.")
    st.metric("Higher than", f"{share_lower:.0%}", border=True, height="stretch",
              help="Share of training modules (out-of-fold scores) with a lower risk score.")

if flagged:
    st.warning("The risk score is at or above the threshold. Prioritise this module for "
               "review or extra testing.", title="Flag for review", icon=":material/flag:")
else:
    st.success("The risk score is below the threshold. This module is not prioritised, "
               "but that does not mean it is defect-free.", title="No flag",
               icon=":material/check_circle:")

with st.container(border=True):
    st.subheader("How to read the score")
    if len(near) >= 30:
        st.markdown(
            f"Among **{len(near):,}** training modules with a similar score "
            f"({max(score - SCORE_WINDOW, 0):.2f}–{min(score + SCORE_WINDOW, 1):.2f}), "
            f"**{near['defects'].mean():.0%}** were actually defective. "
            f"The overall defect rate is {y_train.mean():.0%}."
        )
    else:
        st.markdown("Too few training modules have a similar score to estimate how often "
                    "such modules are defective.")
    st.caption("The score overestimates the real defect rate because the model was trained "
               "with balanced class weights. Use it to rank modules, not as a probability.")

warnings = []
outside = [feature for feature in values
           if values[feature] > X_train[feature].max() or values[feature] < X_train[feature].min()]
if outside:
    warnings.append("Outside the range seen in training: " + ", ".join(f"`{f}`" for f in outside)
                    + ". The model cannot extrapolate, so the score may be unreliable.")
if all(values[feature] == 0 for feature in HALSTEAD_INPUTS) and values["loc"] > 0:
    warnings.append("All Halstead metrics are 0 although the module has lines of code. In JM1 "
                    "this indicates a failed metric extraction; the score relies on line counts.")
if values["loc"] < SMALL_MODULE_LOC:
    warnings.append(f"Small module (under {SMALL_MODULE_LOC} lines). Most defects the model "
                    "missed on the test set were in small modules, whose metrics look like "
                    "those of clean modules.")
for message in warnings:
    st.warning(message, icon=":material/warning:")

st.header("About the model")
with st.container(horizontal=True):
    st.metric("Test ROC-AUC", f"{summary['test_roc_auc']:.3f}", border=True, height="stretch")
    st.metric("Test recall", f"{summary['test_recall']:.0%}", border=True, height="stretch",
              help="Share of defective test modules that were flagged.")
    st.metric("Test precision", f"{summary['test_precision']:.0%}", border=True,
              height="stretch", help="Share of flagged test modules that were defective.")

st.subheader("Limitations")
st.markdown(
    f"""
- Trained on one NASA project written in C (JM1). The threshold is tied to how JM1
  counted lines and tokens; on another project, re-select it on local data first.
- About {1 - summary['test_recall']:.0%} of defective test modules were missed, mostly
  small modules whose metrics look like clean ones.
- Most flagged modules ({1 - summary['test_precision']:.0%} on the test set) turn out to
  be clean: the tool prioritises review, it does not replace it.
- Static code metrics say nothing about requirements, tests or change history, which also
  drive defects.
- Derived Halstead features ({", ".join(DERIVED_FEATURES)}) are not used because they are
  exact formulas of other inputs.
"""
)