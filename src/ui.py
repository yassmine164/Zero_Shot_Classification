
import streamlit as st
from pathlib import Path

def load_css():
    css_path = Path(__file__).parent.parent / "styles" / "main.css"

    with open(css_path, encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )

def render_sidebar():
    st.sidebar.markdown("""
    <div class="sidebar-brand">
        <div style="font-size:35px;">🧠</div>
        <div class="sidebar-title">ZERO-SHOT AI</div>
        <div style="font-size:11px;color:#94a3b8;">
            NLP INTELLIGENCE PLATFORM
        </div>
        <hr style="border-color:#334155;margin-top:18px;">
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.caption("NAVIGATION")
