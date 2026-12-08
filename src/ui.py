
import streamlit as st
from pathlib import Path


# ==========================================
# LOAD CUSTOM CSS
# ==========================================

def load_css():

    css_path = (
        Path(__file__).parent.parent
        / "styles"
        / "main.css"
    )

    if css_path.exists():

        with open(css_path, encoding="utf-8") as file:

            st.markdown(
                f"<style>{file.read()}</style>",
                unsafe_allow_html=True
            )


# ==========================================
# SIDEBAR
# ==========================================



def render_sidebar():
    st.sidebar.markdown(
        """
<div style="text-align:center; padding-top:10px;">
    <div style="font-size:38px; margin-bottom:8px;">🧠</div>
    <div style="font-size:20px; font-weight:700; color:#c4b5fd; letter-spacing:1.5px;">
        ZERO-SHOT AI
    </div>
    <div style="font-size:11px; color:#94a3b8; letter-spacing:1px; margin-top:5px;">
        MULTILINGUAL NLP PLATFORM
    </div>
    <hr style="border:none; border-top:1px solid #334155; margin:20px 0;">
</div>
""",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        """
<div>
    <div style="font-size:11px; color:#94a3b8; font-weight:600; letter-spacing:1px; margin-bottom:12px;">
        SYSTEM STATUS
    </div>
    <div style="display:flex; align-items:center; gap:8px; font-size:13px; color:#cbd5e1;">
        <span style="color:#34d399;">●</span>
        <span>Multilingual AI Engine</span>
    </div>
    <div style="font-size:11px; color:#94a3b8; margin-top:6px;">
        mDeBERTa-v3-base-mnli-xnli
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.sidebar.divider()
    st.sidebar.caption("SUPPORTED LANGUAGES")

    st.sidebar.markdown(
        """
<div style="display:flex; flex-direction:column; gap:10px; font-size:13px; color:#cbd5e1;">
    <div>🇬🇧 English</div>
    <div>🇸🇦 Arabic</div>
    <div>🇫🇷 French <span style="color:#94a3b8;">(Demo)</span></div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.sidebar.divider()
    st.sidebar.caption("NLP PROJECT")
