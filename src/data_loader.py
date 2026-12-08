
from pathlib import Path
import pandas as pd
import streamlit as st

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Results directories
OLD_RESULTS_DIR = BASE_DIR / "results" / "predictions"
MULTILINGUAL_RESULTS_DIR = (
    BASE_DIR / "results" / "multilingual_zero_shot_results"
)


def load_csv(path):
    """Load a CSV file safely."""
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.error(f"Error loading {path.name}: {error}")
        return None


def load_old_predictions():
    """Load the original English model predictions."""
    path = OLD_RESULTS_DIR / "zero_shot_predictions.csv"
    return load_csv(path)


def load_multilingual_predictions():
    """Load the new English-Arabic predictions."""
    path = MULTILINGUAL_RESULTS_DIR / "multilingual_predictions.csv"
    return load_csv(path)


def load_language_metrics():
    path = MULTILINGUAL_RESULTS_DIR / "language_metrics.csv"
    return load_csv(path)


def load_global_metrics():
    path = MULTILINGUAL_RESULTS_DIR / "global_metrics.csv"
    return load_csv(path)


def load_classification_errors():
    path = MULTILINGUAL_RESULTS_DIR / "classification_errors.csv"
    return load_csv(path)


def load_french_demo():
    path = MULTILINGUAL_RESULTS_DIR / "french_demo_predictions.csv"
    return load_csv(path)


def load_experiment_config():
    import json

    path = MULTILINGUAL_RESULTS_DIR / "experiment_config.json"

    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        st.error(f"Error loading experiment configuration: {error}")
        return None


def normalize_label(label):
    """Normalize category names for consistent comparisons."""
    if pd.isna(label):
        return label

    label = str(label).strip().lower()

    aliases = {
        "tech": "technology",
        "sport": "sport",
        "sports": "sport",
    }

    return aliases.get(label, label)


def get_available_languages():
    return {
        "English": "en",
        "Arabic": "ar",
        "French (Demo)": "fr",
    }
