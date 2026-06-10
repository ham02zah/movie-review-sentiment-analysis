import os
import json
import joblib
import streamlit as st

from src.text_preprocessing import clean_text


MODEL_PATH = "models/sentiment_model.joblib"
METRICS_PATH = "reports/metrics.json"


st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered",
)


st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below. The machine learning model will predict "
    "whether the review sentiment is positive or negative."
)


@st.cache_resource
def load_model():
    """Load trained sentiment analysis model."""
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


def load_metrics():
    """Load saved model evaluation metrics."""
    if not os.path.exists(METRICS_PATH):
        return None

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


model = load_model()
metrics = load_metrics()

if model is None:
    st.error(
        "Model not found. Train the model first by running:\n\n"
        "`python3.11 src/train_model.py`"
    )
    st.stop()


review = st.text_area(
    "Enter Movie Review",
    height=200,
    placeholder=(
        "Example: This movie was amazing. The acting was excellent "
        "and the story was emotional..."
    ),
)


if st.button("Predict Sentiment"):
    if not review.strip():
        st.warning("Please enter a movie review.")
    else:
        cleaned_review = clean_text(review)

        prediction = model.predict([cleaned_review])[0]
        probability = model.predict_proba([cleaned_review])[0]

        negative_probability = probability[0]
        positive_probability = probability[1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Positive Review")
            st.write(f"Confidence: {positive_probability:.2%}")
        else:
            st.error("Negative Review")
            st.write(f"Confidence: {negative_probability:.2%}")

        st.subheader("Probability Scores")
        st.write(f"Positive: {positive_probability:.2%}")
        st.write(f"Negative: {negative_probability:.2%}")

        st.progress(float(positive_probability))


st.divider()

st.subheader("Model Evaluation Metrics")

if metrics:
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("F1 Score", f"{metrics['f1_score']:.3f}")
    col5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
else:
    st.info("Metrics file not found. Run training to generate metrics.")


st.divider()

st.subheader("Model Evaluation Visualizations")

graph_paths = {
    "Class Distribution": "visualizations/class_distribution.png",
    "Confusion Matrix": "visualizations/confusion_matrix.png",
    "ROC Curve": "visualizations/roc_curve.png",
    "Model Metrics": "visualizations/model_metrics.png",
}

for title, path in graph_paths.items():
    if os.path.exists(path):
        st.markdown(f"### {title}")
        st.image(path, use_container_width=True)
    else:
        st.warning(f"{title} graph not found. Run training to generate it.")