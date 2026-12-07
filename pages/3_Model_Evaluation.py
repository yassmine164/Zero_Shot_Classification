
import streamlit as st
import pandas as pd
import plotly.express as px

from src.ui import load_css, render_sidebar

st.set_page_config(
    page_title="Overview | Zero-Shot AI",
    page_icon="📊",
    layout="wide"
)

load_css()
render_sidebar()

# HEADER
st.markdown("""
<div class="hero">
    <div class="status">● PERFORMANCE ANALYTICS</div>
    <div class="hero-title">📊 Model Overview</div>
    <div class="hero-subtitle">
        Evaluation and comparison of NLP classification models
    </div>
</div>
""", unsafe_allow_html=True)

# LOAD DATA
@st.cache_data
def load_metrics():
    return pd.read_csv("results/metrics/model_comparison.csv")

try:
    df = load_metrics()

    baseline = df[df["model"].str.contains(
        "TF-IDF", case=False
    )].iloc[0]

    zero_shot = df[df["model"].str.contains(
        "Zero-Shot", case=False
    )].iloc[0]

except Exception as e:
    st.error(f"Unable to load model metrics: {e}")
    st.stop()

# KPI
st.subheader("🎯 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Baseline Accuracy",
    f"{baseline['accuracy']:.2%}"
)

col2.metric(
    "Zero-Shot Accuracy",
    f"{zero_shot['accuracy']:.2%}",
    f"{(zero_shot['accuracy'] - baseline['accuracy'])*100:.2f} pp",
    delta_color="inverse"
)

col3.metric(
    "Baseline Macro F1",
    f"{baseline['macro_f1']:.2%}"
)

col4.metric(
    "Zero-Shot Macro F1",
    f"{zero_shot['macro_f1']:.2%}",
    f"{(zero_shot['macro_f1'] - baseline['macro_f1'])*100:.2f} pp",
    delta_color="inverse"
)

st.divider()

# MODEL COMPARISON
st.subheader("📈 Model Performance Comparison")

accuracy_data = df[["model", "accuracy"]].copy()
accuracy_data["accuracy"] *= 100

f1_data = df[["model", "macro_f1"]].copy()
f1_data["macro_f1"] *= 100

col1, col2 = st.columns(2)

with col1:
    fig = px.bar(
        accuracy_data,
        x="model",
        y="accuracy",
        color="model",
        text="accuracy",
        title="Accuracy Comparison",
        labels={
            "model": "Model",
            "accuracy": "Accuracy (%)"
        },
        color_discrete_sequence=["#818cf8", "#22d3ee"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        template="plotly_dark",
        yaxis_range=[0, 110],
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, width="stretch")

with col2:
    fig = px.bar(
        f1_data,
        x="model",
        y="macro_f1",
        color="model",
        text="macro_f1",
        title="Macro F1 Comparison",
        labels={
            "model": "Model",
            "macro_f1": "Macro F1 (%)"
        },
        color_discrete_sequence=["#818cf8", "#22d3ee"]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        template="plotly_dark",
        yaxis_range=[0, 110],
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(fig, width="stretch")

# EXECUTION TIME
st.divider()
st.subheader("⏱️ Computational Performance")

st.metric(
    "DistilBART Zero-Shot Execution Time",
    f"{zero_shot['execution_time_seconds']:.2f} seconds"
)

# INTERPRETATION
st.markdown("### 🔍 Scientific Interpretation")

st.info("""
The supervised TF-IDF + Logistic Regression model
achieves higher Accuracy and Macro F1 on the BBC News test set.

The Zero-Shot model offers a different advantage:
it can classify texts into candidate categories without
task-specific supervised training.
""")

st.caption(
    "Dataset: BBC News | Models: TF-IDF and DistilBART Zero-Shot"
)
