
import streamlit as st
from src.ui import load_css, render_sidebar


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Zero-Shot AI | Multilingual NLP",
    page_icon="🧠",
    layout="wide"
)

load_css()
render_sidebar()


# ==========================================
# HERO SECTION
# ==========================================



html_code = """
<div style="
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    padding: 36px;
    border-radius: 16px;
    border: 1px solid rgba(196, 181, 253, 0.25);
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
    font-family: sans-serif;
">
    <div style="
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.05em;
        border: 1px solid rgba(52, 211, 153, 0.3);
    ">
        ● MULTILINGUAL AI SYSTEM ONLINE
    </div>
    <h1 style="
        color: #c4b5fd;
        font-size: 42px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 10px;
    ">
        Zero-Shot Intelligence
    </h1>
    <p style="
        color: #cbd5e1;
        font-size: 16px;
        line-height: 1.7;
        margin: 0;
    ">
        Multilingual Natural Language Processing
        · Zero-Shot Text Classification
        · Model Performance Analytics
    </p>
    <div style="
        color: #94a3b8;
        font-size: 13px;
        margin-top: 18px;
        padding-top: 14px;
        border-top: 1px solid rgba(148, 163, 184, 0.15);
    ">
        mDeBERTa-v3-base-mnli-xnli &nbsp; | &nbsp; English · Arabic · French Demonstration
    </div>
</div>
"""

st.markdown(html_code, unsafe_allow_html=True)




# ==========================================
# INTRODUCTION
# ==========================================

st.markdown("## Welcome to Zero-Shot AI Platform")

st.write("""
Explore an interactive multilingual NLP platform
dedicated to Zero-Shot Text Classification.

This project uses a multilingual Natural Language Inference
model to classify news articles into predefined categories
without task-specific supervised training.

You can explore model performance, analyze classification
errors, and test your own texts in different languages.
""")


# ==========================================
# PROJECT OVERVIEW
# ==========================================

st.divider()

st.subheader("🌍 Multilingual Capabilities")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("English", "Evaluated")

with col2:
    st.metric("Arabic", "Evaluated")

with col3:
    st.metric("French", "Demo only")


# ==========================================
# NAVIGATION
# ==========================================

st.divider()

st.subheader("🚀 Explore the Platform")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 📊 Model Overview")
    st.write("""
    Discover global performance metrics,
    language comparisons and the multilingual
    evaluation results.
    """)

    st.page_link(
        "pages/1_Overview.py",
        label="Open Overview",
        icon="📊"
    )

with col2:
    st.markdown("### 🧠 Text Classification")
    st.write("""
    Enter your own text, detect its language
    and obtain a Zero-Shot category prediction.
    """)

    st.page_link(
        "pages/2_Text_Classification.py",
        label="Try Classification",
        icon="🧠"
    )

with col3:
    st.markdown("### 🔬 Model Evaluation")
    st.write("""
    Explore confusion matrices, classification
    reports and detailed error analysis.
    """)

    st.page_link(
        "pages/3_Model_Evaluation.py",
        label="Open Evaluation",
        icon="🔬"
    )


# ==========================================
# METHODOLOGY
# ==========================================

st.divider()

st.subheader("🔬 Project Methodology")

st.write("""
The project follows a multilingual Zero-Shot classification
pipeline based on the mDeBERTa-v3-base-mnli-xnli model.

The evaluation uses English and Arabic news datasets
containing 2,000 articles in total.

French classification is available as a functional
demonstration using 10 synthetic examples. It is not
included in the benchmark evaluation.
""")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center;color:#94a3b8;font-size:12px;">
    MASTER DATA SCIENCE · MULTILINGUAL NLP PROJECT
    <br>
    Zero-Shot Text Classification · English · Arabic · French Demo
</div>
""", unsafe_allow_html=True)
