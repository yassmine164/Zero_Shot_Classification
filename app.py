
import streamlit as st
from src.ui import load_css, render_sidebar

st.set_page_config(
    page_title="Zero-Shot AI",
    layout="wide"
)

load_css()
render_sidebar()

st.markdown("""
<div class="hero">
    <div class="status">● AI SYSTEM ONLINE</div>
    <div class="hero-title">
         Zero-Shot Intelligence
    </div>
    <div class="hero-subtitle">
        Natural Language Processing · Text Classification
        · Model Performance Analytics
    </div>
    <br>
    <div style="color:#94a3b8;font-size:13px;">
        BBC News Dataset &nbsp; | &nbsp;
        TF-IDF &nbsp; vs &nbsp; DistilBART Zero-Shot
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("## Welcome to Zero-Shot AI Platform")

st.write("""
Explore an interactive NLP platform dedicated to
Zero-Shot Text Classification.

Analyze model performance, classify your own texts,
and explore the capabilities of Natural Language Processing.
""")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.markdown("###  Model Overview")
    st.write("Explore performance metrics and compare both models.")
    st.page_link(
        "pages/1_Overview.py",
        label="Open Overview",
    )

with col2:
    st.markdown("###  Text Classification")
    st.write("Test the Zero-Shot model with your own text.")
    st.page_link(
        "pages/2_Text_Classification.py",
        label="Try Classification",
    )

st.divider()

st.markdown("""
<div style="text-align:center;color:#94a3b8;font-size:12px;">
    MASTER DATA SCIENCE · NLP PROJECT
</div>
""", unsafe_allow_html=True)
