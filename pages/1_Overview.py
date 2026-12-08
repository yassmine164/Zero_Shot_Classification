
import streamlit as st
import pandas as pd
import plotly.express as px

from src.ui import load_css, render_sidebar
from src.data_loader import (
    load_global_metrics,
    load_language_metrics,
    load_old_predictions,
    load_multilingual_predictions,
)
from src.evaluation import compare_models


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Overview | Zero-Shot AI",
    page_icon="📊",
    layout="wide"
)

load_css()
render_sidebar()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="status">● MULTILINGUAL AI SYSTEM</div>
    <div class="hero-title">Zero-Shot Intelligence Overview</div>
    <div class="hero-subtitle">
        Multilingual Natural Language Processing
        · English · Arabic · French Demo
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def get_dashboard_data():
    return {
        "global": load_global_metrics(),
        "languages": load_language_metrics(),
        "old": load_old_predictions(),
        "multilingual": load_multilingual_predictions()
    }


data = get_dashboard_data()

global_df = data["global"]
language_df = data["languages"]
old_df = data["old"]
multi_df = data["multilingual"]


if global_df is None or global_df.empty:
    st.error("Global metrics file is missing or empty.")
    st.stop()

if language_df is None or language_df.empty:
    st.error("Language metrics file is missing or empty.")
    st.stop()

if multi_df is None or multi_df.empty:
    st.error("Multilingual predictions file is missing or empty.")
    st.stop()


# --------------------------------------------------
# GLOBAL PERFORMANCE
# --------------------------------------------------

global_metrics = global_df.iloc[0]

st.subheader("🎯 Global Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Accuracy",
    f"{global_metrics['accuracy']:.2%}"
)

c2.metric(
    "Macro Precision",
    f"{global_metrics['macro_precision']:.2%}"
)

c3.metric(
    "Macro Recall",
    f"{global_metrics['macro_recall']:.2%}"
)

c4.metric(
    "Macro F1-score",
    f"{global_metrics['macro_f1']:.2%}"
)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

st.divider()
st.subheader("🌍 Multilingual Dataset")

total_samples = len(multi_df)

language_names = {
    "en": "English",
    "ar": "Arabic",
    "fr": "French"
}

language_display = language_df.copy()

language_display["Language"] = (
    language_display["language"]
    .map(language_names)
    .fillna(language_display["language"])
)

c1, c2, c3 = st.columns(3)

c1.metric("Total evaluated articles", f"{total_samples:,}")

c2.metric(
    "Languages evaluated",
    str(language_df["language"].nunique())
)

c3.metric(
    "Classification errors",
    f"{int((multi_df['true_label'] != multi_df['predicted_label']).sum()):,}"
)


# --------------------------------------------------
# PERFORMANCE BY LANGUAGE
# --------------------------------------------------

st.divider()
st.subheader("📈 Performance by Language")

language_metric = st.selectbox(
    "Select a metric",
    ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
    format_func=lambda x: x.replace("_", " ").title()
)

fig = px.bar(
    language_display,
    x="Language",
    y=language_metric,
    color="Language",
    text=language_display[language_metric].map(
        lambda x: f"{x:.2%}"
    ),
    title=f"{language_metric.replace('_', ' ').title()} by Language"
)

fig.update_traces(textposition="outside")

fig.update_layout(
    yaxis_range=[0, 1.1],
    showlegend=False,
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

st.divider()
st.subheader("🔬 English Model Comparison")

if old_df is not None:

    comparison_df = compare_models(old_df, multi_df)

    if not comparison_df.empty:

        comparison_metric = st.selectbox(
            "Select comparison metric",
            ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
            format_func=lambda x: x.replace("_", " ").title(),
            key="comparison_metric"
        )

        fig = px.bar(
            comparison_df,
            x="model",
            y=comparison_metric,
            color="model",
            text=comparison_df[comparison_metric].map(
                lambda x: f"{x:.2%}"
            ),
            title=f"English Models — {comparison_metric.replace('_', ' ').title()}"
        )

        fig.update_traces(textposition="outside")

        fig.update_layout(
            yaxis_range=[0, 1.1],
            showlegend=False,
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            comparison_df.style.format({
                "accuracy": "{:.2%}",
                "macro_precision": "{:.2%}",
                "macro_recall": "{:.2%}",
                "macro_f1": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "The comparison is indicative: the old and new models "
            "were evaluated on datasets with different sample counts. "
            "A direct performance claim requires comparable test sets."
        )

else:
    st.warning("Original English predictions are unavailable.")


# --------------------------------------------------
# FRENCH DEMONSTRATION NOTICE
# --------------------------------------------------

st.divider()
st.subheader("🇫🇷 French Demonstration")

st.info(
    "French is currently available as a functional demonstration "
    "using 10 synthetic examples. These examples are not part "
    "of the English-Arabic evaluation and must not be interpreted "
    "as a reliable French performance benchmark."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Zero-Shot NLP Project | Multilingual Classification | "
    "English · Arabic · French Demonstration"
)
