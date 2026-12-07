
import streamlit as st
import pandas as pd
import plotly.express as px

from transformers import pipeline
from src.ui import load_css, render_sidebar

# CONFIGURATION
st.set_page_config(
    page_title="Text Classification | Zero-Shot AI",
    page_icon="🧠",
    layout="wide"
)

load_css()
render_sidebar()

MODEL_NAME = "valhalla/distilbart-mnli-12-1"

DEFAULT_LABELS = [
    "business",
    "entertainment",
    "politics",
    "sport",
    "technology"
]

# LOAD MODEL
@st.cache_resource(show_spinner=False)
def load_model():
    return pipeline(
        "zero-shot-classification",
        model=MODEL_NAME
    )

# HEADER
st.markdown("""
<div class="hero">
    <div class="status">● AI CLASSIFICATION ENGINE</div>
    <div class="hero-title"> Text Classification Studio</div>
    <div class="hero-subtitle">
        Classify any text using Zero-Shot Learning.
        No task-specific training required.
    </div>
</div>
""", unsafe_allow_html=True)

# INPUT TEXT
st.subheader(" Enter Your Text")

text_input = st.text_area(
    "Article or text",
    height=220,
    placeholder="Paste your news article here...",
    label_visibility="collapsed"
)

st.caption(f"Characters: {len(text_input)}")

st.divider()

# CANDIDATE LABELS
st.subheader(" Candidate Categories")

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
    label.strip().lower()
    for label in custom_labels.split(",")
    if label.strip()
]

candidate_labels = list(dict.fromkeys(
    selected_labels + custom_list
))

st.caption(
    f"{len(candidate_labels)} categories selected"
)

st.divider()

# CLASSIFICATION BUTTON
if st.button(
    "Analyze Text",
    type="primary",
    width="stretch"
):

    if not text_input.strip():
        st.warning("Please enter some text.")

    elif len(candidate_labels) < 2:
        st.warning("Select at least two candidate categories.")

    else:
        try:
            with st.spinner(
                " Loading model and analyzing your text..."
            ):
                classifier = load_model()

                result = classifier(
                    text_input,
                    candidate_labels=candidate_labels,
                    hypothesis_template=(
                        "This news article is about {}."
                    ),
                    multi_label=False,
                    truncation=True
                )

            st.success("Classification completed successfully!")

            # PREDICTION
            predicted_label = result["labels"][0]
            predicted_score = result["scores"][0]

            st.divider()
            st.subheader(" Classification Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Category",
                    predicted_label.upper()
                )

            with col2:
                st.metric(
                    "Top Model Score",
                    f"{predicted_score:.2%}"
                )

            # CONFIDENCE SCORES
            st.divider()
            st.subheader(" Candidate Category Scores")

            scores_df = pd.DataFrame({
                "Category": result["labels"],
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
                title="Classification Score Distribution"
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

            # RESULTS TABLE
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
                f"The model selected **{predicted_label}** "
                "as the best match among the candidate categories."
            )

            st.caption(
                "Important: these are relative model scores, "
                "not calibrated probabilities. Results depend "
                "on the candidate categories provided."
            )

        except Exception as e:
            st.error(f"Classification error: {e}")

# FOOTER
st.divider()

st.caption(
    "Zero-Shot NLP Application | DistilBART | Master Data Science"
)
