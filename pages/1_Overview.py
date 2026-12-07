
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from src.ui import load_css, render_sidebar


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Model Evaluation | Zero-Shot AI",
    page_icon="📈",
    layout="wide"
)

load_css()
render_sidebar()


# HEADER
st.markdown("""
<div class="hero">
    <div class="status">● MODEL EVALUATION CENTER</div>
    <div class="hero-title">📈 Model Evaluation</div>
    <div class="hero-subtitle">
        Deep analysis of classification performance,
        prediction quality and model errors.
    </div>
</div>
""", unsafe_allow_html=True)



@st.cache_data
def load_data():
    baseline = pd.read_csv(
        "results/predictions/baseline_predictions.csv"
    )

    zero_shot = pd.read_csv(
        "results/predictions/zero_shot_predictions.csv"
    )

    # Rename the true label column
    zero_shot = zero_shot.rename(
    columns={"label_text": "true_label"}
)

    return baseline, zero_shot


try:
    baseline_df, zero_df = load_data()

except Exception as e:
    st.error(f"Could not load prediction files: {e}")
    st.stop()


# CHECK DATA
required_columns = [
    "text",
    "true_label",
    "predicted_label"
]

for name, df in [
    ("Baseline", baseline_df),
    ("Zero-Shot", zero_df)
]:
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        st.error(
            f"{name} prediction file is missing columns: {missing}"
        )
        st.stop()

    if df.empty:
        st.error(f"{name} prediction file is empty.")
        st.stop()


# MODEL SELECTION
st.divider()
st.subheader("🔬 Select Model")

model_choice = st.selectbox(
    "Choose a model to evaluate",
    [
        "DistilBART Zero-Shot",
        "TF-IDF + Logistic Regression"
    ],
    key="overview_selector_model"
)

if model_choice == "DistilBART Zero-Shot":
    predictions = zero_df.copy()
else:
    predictions = baseline_df.copy()


# PREPARE LABELS
y_true = predictions["true_label"].astype(str).str.strip()
y_pred = predictions["predicted_label"].astype(str).str.strip()

labels = sorted(set(y_true) | set(y_pred))


# CLASSIFICATION REPORT
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

class_df = pd.DataFrame(report).T

class_df = (
    class_df.loc[labels, ["precision", "recall", "f1-score", "support"]]
    .reset_index()
    .rename(columns={"index": "Category"})
)


# OVERALL PERFORMANCE
st.divider()
st.subheader("🎯 Overall Performance")

accuracy = (y_true == y_pred).mean()

macro_precision = report["macro avg"]["precision"]
macro_recall = report["macro avg"]["recall"]
macro_f1 = report["macro avg"]["f1-score"]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy:.2%}")
c2.metric("Macro Precision", f"{macro_precision:.2%}")
c3.metric("Macro Recall", f"{macro_recall:.2%}")
c4.metric("Macro F1-score", f"{macro_f1:.2%}")


# CONFUSION MATRIX
st.divider()
st.subheader("🔲 Confusion Matrix")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

fig = px.imshow(
    cm,
    x=labels,
    y=labels,
    text_auto=True,
    color_continuous_scale="Purples",
    labels={
        "x": "Predicted Label",
        "y": "True Label",
        "color": "Number of articles"
    },
    title=f"Confusion Matrix — {model_choice}"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Rows represent actual categories; columns represent predicted categories."
)


# PERFORMANCE BY CATEGORY
st.divider()
st.subheader(" Performance by Category")

metric_choice = st.selectbox(
    "Select evaluation metric",
    ["precision", "recall", "f1-score"],
    key="overview_selector_metric"
)

fig = px.bar(
    class_df,
    x="Category",
    y=metric_choice,
    color=metric_choice,
    text=class_df[metric_choice].apply(
        lambda x: f"{x:.2%}"
    ),
    color_continuous_scale=["#6366f1", "#22d3ee"],
    title=f"{metric_choice.title()} by Category"
)

fig.update_traces(
    textposition="outside"
)

fig.update_layout(
    template="plotly_dark",
    yaxis_range=[0, 1.1],
    coloraxis_showscale=False,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ERROR ANALYSIS
st.divider()
st.subheader("⚠️ Error Analysis")

errors = predictions.loc[
    y_true.ne(y_pred)
].copy()

error_count = len(errors)
error_rate = error_count / len(predictions)

st.metric(
    "Misclassified Articles",
    f"{error_count} / {len(predictions)}",
    f"{error_rate:.2%} error rate"
)

if not errors.empty:

    display_columns = [
    col for col in [
        "true_label",
        "predicted_label",
        "text"
    ]
    if col in errors.columns
]

    st.dataframe(
        errors[display_columns].head(20),
        use_container_width=True,
        hide_index=True
    )

else:
    st.success("No classification errors found.")


# DETAILED REPORT
with st.expander("📋 View detailed classification report"):

    st.dataframe(
        class_df,
        use_container_width=True,
        hide_index=True
    )


# FOOTER
st.divider()

st.caption(
    "Zero-Shot NLP Project | Model Evaluation"
)

