
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.ui import load_css, render_sidebar
from src.data_loader import (
    load_global_metrics,
    load_language_metrics,
    load_multilingual_predictions,
    load_classification_errors,
    load_french_demo
)


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Model Evaluation | Zero-Shot AI",
    page_icon="📊",
    layout="wide"
)

load_css()
render_sidebar()

LABELS = [
    "business",
    "entertainment",
    "politics",
    "sport",
    "technology"
]

LANGUAGE_NAMES = {
    "en": "English",
    "ar": "Arabic",
    "fr": "French"
}


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="status">● PERFORMANCE ANALYTICS</div>
    <div class="hero-title">Model Evaluation</div>
    <div class="hero-subtitle">
        Multilingual Zero-Shot Classification
        · Metrics · Confusion Matrix · Error Analysis
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD RESULTS
# ==========================================

@st.cache_data
def load_evaluation_data():

    return {
        "global": load_global_metrics(),
        "languages": load_language_metrics(),
        "predictions": load_multilingual_predictions(),
        "errors": load_classification_errors(),
        "french": load_french_demo()
    }


data = load_evaluation_data()

global_df = data["global"]
language_df = data["languages"]
predictions_df = data["predictions"]
errors_df = data["errors"]
french_df = data["french"]


if any(
    value is None
    for value in [
        global_df,
        language_df,
        predictions_df,
        errors_df
    ]
):
    st.error(
        "Some evaluation files are missing. "
        "Please check results/multilingual_zero_shot_results/."
    )
    st.stop()


# ==========================================
# GLOBAL PERFORMANCE
# ==========================================

st.subheader("🎯 Global Model Performance")

global_metrics = global_df.iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Accuracy",
    f"{global_metrics['accuracy']:.2%}"
)

col2.metric(
    "Macro Precision",
    f"{global_metrics['macro_precision']:.2%}"
)

col3.metric(
    "Macro Recall",
    f"{global_metrics['macro_recall']:.2%}"
)

col4.metric(
    "Macro F1-score",
    f"{global_metrics['macro_f1']:.2%}"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Evaluated Articles",
    f"{int(global_metrics['samples']):,}"
)

col2.metric(
    "Languages",
    str(global_metrics["languages"])
)

col3.metric(
    "Classification Errors",
    f"{len(errors_df):,}"
)

st.divider()


# ==========================================
# LANGUAGE FILTER
# ==========================================

st.subheader("🌍 Evaluation by Language")

language_options = {
    "All languages": "all",
    "English": "en",
    "Arabic": "ar"
}

selected_language_name = st.selectbox(
    "Select evaluation language",
    options=list(language_options.keys())
)

selected_language = language_options[selected_language_name]

if selected_language == "all":
    evaluation_df = predictions_df.copy()
else:
    evaluation_df = predictions_df[
        predictions_df["language"] == selected_language
    ].copy()


if evaluation_df.empty:
    st.warning("No evaluation data available for this language.")
    st.stop()


# Calculate filtered metrics

y_true = evaluation_df["true_label"]
y_pred = evaluation_df["predicted_label"]

accuracy = accuracy_score(y_true, y_pred)

macro_precision = precision_score(
    y_true,
    y_pred,
    labels=LABELS,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    labels=LABELS,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=LABELS,
    average="macro",
    zero_division=0
)


col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("Macro Precision", f"{macro_precision:.2%}")
col3.metric("Macro Recall", f"{macro_recall:.2%}")
col4.metric("Macro F1", f"{macro_f1:.2%}")

st.caption(
    f"Evaluation based on {len(evaluation_df):,} articles."
)

st.divider()


# ==========================================
# PERFORMANCE BY LANGUAGE
# ==========================================

st.subheader("📈 Performance Comparison by Language")

language_display = language_df.copy()

language_display["Language"] = language_display["language"].map(
    LANGUAGE_NAMES
)

metric_columns = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

chart_df = language_display.melt(
    id_vars=["Language"],
    value_vars=metric_columns,
    var_name="Metric",
    value_name="Score"
)

chart_df["Score"] *= 100

chart_df["Metric"] = chart_df["Metric"].str.replace(
    "_", " "
).str.title()

fig = px.bar(
    chart_df,
    x="Language",
    y="Score",
    color="Metric",
    barmode="group",
    text=chart_df["Score"].apply(
        lambda x: f"{x:.1f}%"
    ),
    title="English vs Arabic Performance"
)

fig.update_traces(textposition="outside")

fig.update_layout(
    template="plotly_dark",
    yaxis=dict(
        title="Performance (%)",
        range=[0, 115]
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(
    fig,
    width="stretch",
    config={"displayModeBar": True}
)

st.divider()


# ==========================================
# CONFUSION MATRIX
# ==========================================

st.subheader("🔬 Confusion Matrix")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=LABELS
)

fig = px.imshow(
    cm,
    x=LABELS,
    y=LABELS,
    text_auto=True,
    color_continuous_scale="Blues",
    labels={
        "x": "Predicted Label",
        "y": "True Label",
        "color": "Articles"
    },
    title=f"Confusion Matrix — {selected_language_name}"
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(
    fig,
    width="stretch",
    config={"displayModeBar": True}
)

st.caption(
    "Rows represent actual categories, while columns represent "
    "predicted categories. The diagonal contains correct predictions."
)

st.divider()


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

st.subheader("📋 Classification Report")

report = classification_report(
    y_true,
    y_pred,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T

report_df = report_df.rename(
    columns={
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1-score",
        "support": "Support"
    }
)

report_df = report_df[
    ["Precision", "Recall", "F1-score", "Support"]
]

st.dataframe(
    report_df.style.format({
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1-score": "{:.2%}",
        "Support": "{:.0f}"
    }),
    width="stretch"
)

st.divider()


# ==========================================
# ERROR ANALYSIS
# ==========================================

st.subheader("⚠️ Classification Error Analysis")

if selected_language == "all":
    filtered_errors = errors_df.copy()
else:
    filtered_errors = errors_df[
        errors_df["language"] == selected_language
    ].copy()

st.metric(
    "Misclassified Articles",
    len(filtered_errors)
)

if not filtered_errors.empty:

    error_columns = [
        "text",
        "true_label",
        "predicted_label",
        "language"
    ]

    error_columns = [
        column
        for column in error_columns
        if column in filtered_errors.columns
    ]

    st.dataframe(
        filtered_errors[error_columns],
        width="stretch",
        hide_index=True
    )

    csv = filtered_errors.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Classification Errors",
        data=csv,
        file_name="classification_errors.csv",
        mime="text/csv"
    )

else:
    st.success("No classification errors found for this selection.")

st.divider()


# ==========================================
# FRENCH DEMONSTRATION
# ==========================================

st.subheader("🇫🇷 French Classification Demonstration")

if french_df is not None and not french_df.empty:

    french_accuracy = accuracy_score(
        french_df["true_label_demo"],
        french_df["predicted_label"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Demo Examples",
        len(french_df)
    )

    col2.metric(
        "Demo Accuracy",
        f"{french_accuracy:.2%}"
    )

    st.warning(
        "These 10 French examples are synthetic demonstration "
        "data. Their accuracy must not be interpreted as a "
        "reliable French model performance benchmark."
    )

    with st.expander("View French demonstration predictions"):

        st.dataframe(
            french_df[
                [
                    "text",
                    "true_label_demo",
                    "predicted_label"
                ]
            ],
            width="stretch",
            hide_index=True
        )

else:
    st.info("French demonstration results are not available.")


# ==========================================
# COMPUTATIONAL PERFORMANCE
# ==========================================

st.divider()

st.subheader("⏱️ Computational Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Model Execution Time",
    f"{global_metrics['execution_time_seconds']:.2f} seconds"
)

col2.metric(
    "Model Loading Time",
    f"{global_metrics['model_loading_time_seconds']:.2f} seconds"
)


# ==========================================
# SCIENTIFIC INTERPRETATION
# ==========================================

st.divider()

st.subheader("🔍 Scientific Interpretation")

st.info("""
The multilingual mDeBERTa model achieves an overall accuracy
of approximately 75.90% across English and Arabic news articles.

Performance differs between languages. English achieves a
higher accuracy than Arabic, indicating that classification
quality is influenced by language and dataset characteristics.

The confusion matrix and classification report provide
additional insight into category-level performance.

French is presented separately as a functional demonstration
and is not included in the multilingual benchmark.
""")

st.caption(
    "Zero-Shot NLP Project | mDeBERTa-v3-base-mnli-xnli "
    "| English · Arabic · French Demonstration"
)
