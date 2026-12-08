
import streamlit as st
import pandas as pd
import plotly.express as px

from transformers import pipeline
from langdetect import detect, DetectorFactory, LangDetectException
from src.ui import load_css, render_sidebar


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Text Classification | Zero-Shot AI",
    page_icon="🧠",
    layout="wide"
)

load_css()
render_sidebar()

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

DetectorFactory.seed = 0

DEFAULT_LABELS = [
    "business",
    "entertainment",
    "politics",
    "sport",
    "technology"
]

LANGUAGES = {
    "Automatic detection": "auto",
    "English": "en",
    "Français": "fr",
    "العربية": "ar"
}

TRANSLATIONS = {
    "en": {
        "business": "business",
        "entertainment": "entertainment",
        "politics": "politics",
        "sport": "sport",
        "technology": "technology",
        "template": "This news article is about {}."
    },
    "fr": {
        "business": "économie et affaires",
        "entertainment": "divertissement",
        "politics": "politique",
        "sport": "sport",
        "technology": "technologie",
        "template": "Cet article d'actualité parle de {}."
    },
    "ar": {
        "business": "الأعمال والاقتصاد",
        "entertainment": "الترفيه",
        "politics": "السياسة",
        "sport": "الرياضة",
        "technology": "التكنولوجيا",
        "template": "هذا المقال الإخباري يتحدث عن {}."
    }
}


# ==========================================
# LOAD MULTILINGUAL MODEL
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model():
    return pipeline(
        "zero-shot-classification",
        model=MODEL_NAME
    )


# ==========================================
# LANGUAGE DETECTION
# ==========================================

def detect_language(text):
    try:
        detected = detect(text)

        if detected in ["en", "fr", "ar"]:
            return detected

        return "en"

    except LangDetectException:
        return None


LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "ar": "Arabic"
}


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="status">● MULTILINGUAL AI CLASSIFICATION ENGINE</div>
    <div class="hero-title">Text Classification Studio</div>
    <div class="hero-subtitle">
        Classify text in English, French and Arabic
        using Multilingual Zero-Shot Learning.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LANGUAGE SELECTION
# ==========================================

st.subheader("🌍 Select Text Language")

language_choice = st.selectbox(
    "Language",
    options=list(LANGUAGES.keys()),
    index=0
)

selected_language = LANGUAGES[language_choice]

st.caption(
    "Choose automatic detection or manually specify "
    "the language of your text."
)


# ==========================================
# INPUT TEXT
# ==========================================

st.subheader("📝 Enter Your Text")

text_input = st.text_area(
    "Article or text",
    height=220,
    placeholder="Paste your English, French or Arabic news article here...",
    label_visibility="collapsed"
)

st.caption(f"Characters: {len(text_input)}")

st.divider()


# ==========================================
# CANDIDATE LABELS
# ==========================================

st.subheader("🎯 Candidate Categories")

selected_labels = st.multiselect(
    "Select categories to compare",
    options=DEFAULT_LABELS,
    default=DEFAULT_LABELS
)

custom_labels = st.text_input(
    "Add custom categories (optional)",
    placeholder="Example: science, health, education"
)

custom_list = [
    label.strip()
    for label in custom_labels.replace("،", ",").split(",")
    if label.strip()
]

st.caption(
    f"{len(selected_labels) + len(custom_list)} categories selected"
)

st.divider()


# ==========================================
# CLASSIFICATION
# ==========================================

if st.button(
    "Analyze Text",
    type="primary",
    width="stretch"
):

    if not text_input.strip():
        st.warning("Please enter some text.")

    elif len(text_input.strip()) < 20:
        st.warning(
            "Please enter a longer text to improve language "
            "detection and classification reliability."
        )

    elif len(selected_labels) + len(custom_list) < 2:
        st.warning("Select at least two candidate categories.")

    else:

        # LANGUAGE DETECTION
        if selected_language == "auto":

            detected_language = detect_language(text_input)

            if detected_language is None:
                st.error(
                    "Unable to detect the language. "
                    "Please select it manually."
                )
                st.stop()

            language = detected_language

        else:
            language = selected_language

        st.info(
            f"Detected / selected language: "
            f"**{LANGUAGE_NAMES[language]}**"
        )

        # LOCALIZE DEFAULT CATEGORIES
        translations = TRANSLATIONS[language]

        localized_labels = [
            translations[label]
            for label in selected_labels
        ]

        # KEEP CUSTOM LABELS
        candidate_labels = list(dict.fromkeys(
            localized_labels + custom_list
        ))

        # MAP LOCALIZED LABELS TO STANDARD LABELS
        label_mapping = {
            translations[label]: label
            for label in selected_labels
        }

        try:

            with st.spinner(
                "Loading multilingual model and analyzing your text..."
            ):

                classifier = load_model()

                result = classifier(
                    text_input,
                    candidate_labels=candidate_labels,
                    hypothesis_template=translations["template"],
                    multi_label=False,
                    truncation=True
                )

            st.success("Classification completed successfully!")

            # ======================================
            # PREDICTION
            # ======================================

            predicted_label = result["labels"][0]
            predicted_score = result["scores"][0]

            standard_prediction = label_mapping.get(
                predicted_label,
                predicted_label
            )

            st.divider()
            st.subheader("📊 Classification Result")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Predicted Category",
                    standard_prediction.upper()
                )

            with col2:
                st.metric(
                    "Top Model Score",
                    f"{predicted_score:.2%}"
                )

            with col3:
                st.metric(
                    "Language",
                    LANGUAGE_NAMES[language]
                )

            # ======================================
            # CONFIDENCE SCORES
            # ======================================

            st.divider()
            st.subheader("📈 Candidate Category Scores")

            scores_df = pd.DataFrame({
                "Category": [
                    label_mapping.get(label, label)
                    for label in result["labels"]
                ],
                "Score": result["scores"]
            }).sort_values(
                "Score",
                ascending=True
            )

            fig = px.bar(
                scores_df,
                x="Score",
                y="Category",
                orientation="h",
                color="Score",
                text=scores_df["Score"].apply(
                    lambda x: f"{x:.2%}"
                ),
                color_continuous_scale=[
                    "#6366f1",
                    "#22d3ee"
                ],
                title="Multilingual Classification Score Distribution"
            )

            fig.update_traces(
                textposition="outside"
            )

            fig.update_layout(
                template="plotly_dark",
                xaxis=dict(
                    range=[0, 1.12],
                    title="Model Score"
                ),
                yaxis_title="Candidate Category",
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            # ======================================
            # DETAILED RESULTS
            # ======================================

            with st.expander("View detailed scores"):

                display_df = scores_df.sort_values(
                    "Score",
                    ascending=False
                ).copy()

                display_df["Score"] = display_df["Score"].map(
                    lambda x: f"{x:.4%}"
                )

                st.dataframe(
                    display_df,
                    width="stretch",
                    hide_index=True
                )

            st.info(
                f"The model selected **{standard_prediction}** "
                f"as the best match for this {LANGUAGE_NAMES[language]} text."
            )

            st.caption(
                "Important: Model scores are relative scores, "
                "not calibrated probabilities. Results depend on "
                "the candidate categories and hypothesis template."
            )

            if language == "fr":
                st.warning(
                    "French classification is available for demonstration. "
                    "The current evaluation dataset does not provide "
                    "a reliable French performance benchmark."
                )

        except Exception as e:
            st.error(f"Classification error: {e}")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Zero-Shot NLP Application | mDeBERTa Multilingual "
    "| English · French · Arabic"
)
