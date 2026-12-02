"""Titanic Survival Predictor.

A Streamlit app that wraps the Decision Tree trained in
notebooks/Titanic-Decision-Tree.ipynb. The model and the feature order are
loaded from model.joblib and feature_columns.joblib.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths (relative to this file, so they work locally and on Streamlit Cloud)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
FEATURES_PATH = BASE_DIR / "feature_columns.joblib"
CONFUSION_MATRIX_PATH = BASE_DIR / "charts" / "01_confusion_matrix.png"
DEPTH_CHART_PATH = BASE_DIR / "charts" / "03_depth_vs_accuracy.png"

# ---------------------------------------------------------------------------
# Constants taken from the notebook
# ---------------------------------------------------------------------------
# Same encoding as the notebook: male -> 0, female -> 1
SEX_ENCODING = {"Male": 0, "Female": 1}
CLASS_LABELS = {1: "1st class", 2: "2nd class", 3: "3rd class"}

# Results reported in the notebook (143-passenger test set)
TEST_ACCURACY = 0.7972
BASELINE_ACCURACY = 0.5944
TRAIN_SAMPLES = 571
TEST_SAMPLES = 143

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load the trained model and the feature order once per server process."""
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    return model, feature_columns


def build_input_row(pclass, sex_label, age, fare, feature_columns):
    """Return a one-row DataFrame in the exact column order used for training."""
    row = {
        "pclass": pclass,
        "sex": SEX_ENCODING[sex_label],
        "age": age,
        "fare": fare,
    }
    return pd.DataFrame([row])[feature_columns]


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
try:
    model, feature_columns = load_artifacts()
except FileNotFoundError:
    st.error(
        "model.joblib or feature_columns.joblib was not found. "
        "Run the last cell of the notebook to create them, and keep them "
        "in the same folder as app.py."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: passenger inputs (the prediction updates live as these change)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Passenger details")

    pclass = st.selectbox(
        "Passenger class",
        options=list(CLASS_LABELS),
        index=2,
        format_func=lambda value: CLASS_LABELS[value],
    )
    sex_label = st.radio("Sex", options=list(SEX_ENCODING), horizontal=True)
    age = st.number_input(
        "Age (years)", min_value=0.42, max_value=80.0, value=28.0, step=1.0
    )
    fare = st.number_input(
        "Ticket fare", min_value=0.0, max_value=512.33, value=14.45, step=1.0
    )

    st.caption("Input ranges match the passengers the model was trained on.")

# ---------------------------------------------------------------------------
# Live prediction
# ---------------------------------------------------------------------------
X_input = build_input_row(pclass, sex_label, age, fare, feature_columns)

prediction = int(model.predict(X_input)[0])
probabilities = model.predict_proba(X_input)[0]
survival_probability = float(probabilities[list(model.classes_).index(1)])

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter a passenger's details in the sidebar. A Decision Tree trained on "
    "historical Titanic data predicts whether that passenger would have survived."
)

tab_predict, tab_model = st.tabs(["Prediction", "About the model"])

with tab_predict:
    if prediction == 1:
        st.success("### ✅ Predicted: Survived")
    else:
        st.error("### ❌ Predicted: Did not survive")

    col_survive, col_not_survive = st.columns(2)
    col_survive.metric("Chance of survival", f"{survival_probability:.0%}")
    col_not_survive.metric("Chance of not surviving", f"{1 - survival_probability:.0%}")
    st.progress(survival_probability)

    st.caption(
        "The percentage is the share of training passengers with that outcome "
        "in the tree's final group, so treat it as a rough indication, not a "
        "calibrated probability."
    )

    with st.expander("See the exact input sent to the model"):
        st.dataframe(X_input, hide_index=True)
        st.caption("Sex is encoded as Male = 0, Female = 1, as in the notebook.")

with tab_model:
    st.subheader("Model")
    st.write(
        "Decision Tree classifier (`max_depth=4`, `random_state=42`) trained on "
        f"{TRAIN_SAMPLES} passengers and evaluated on {TEST_SAMPLES} unseen "
        "passengers. Features: passenger class, sex, age and fare."
    )

    col_acc, col_base = st.columns(2)
    col_acc.metric("Test accuracy", f"{TEST_ACCURACY:.2%}")
    col_base.metric("Baseline (always 'did not survive')", f"{BASELINE_ACCURACY:.2%}")

    st.subheader("Feature importance")
    importance = pd.Series(model.feature_importances_, index=feature_columns)
    st.bar_chart(importance.sort_values(ascending=False))

    if CONFUSION_MATRIX_PATH.exists():
        st.subheader("Confusion matrix (test set)")
        st.image(str(CONFUSION_MATRIX_PATH))

    if DEPTH_CHART_PATH.exists():
        st.subheader("Depth vs accuracy")
        st.image(str(DEPTH_CHART_PATH))

st.divider()
st.caption(
    "Educational project built from historical data. Predictions describe "
    "patterns in the dataset and are not real-world forecasts."
)