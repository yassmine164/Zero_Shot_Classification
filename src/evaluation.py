
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def normalize_label(label):
    """Normalize category names."""
    if pd.isna(label):
        return label

    label = str(label).strip().lower()

    aliases = {
        "tech": "technology",
        "sports": "sport",
    }

    return aliases.get(label, label)


def prepare_predictions(
    df,
    true_col="true_label",
    pred_col="predicted_label"
):

    if df is None or df.empty:
        return None

    required = [true_col, pred_col]

    if not all(col in df.columns for col in required):
        raise ValueError(
            f"Missing columns. Expected: {required}"
        )

    data = df[[true_col, pred_col]].copy()
    data.columns = ["true_label", "predicted_label"]

    data = data.dropna()

    data["true_label"] = data["true_label"].apply(normalize_label)
    data["predicted_label"] = data["predicted_label"].apply(normalize_label)

    return data


def calculate_metrics(df, true_col="true_label",
                      pred_col="predicted_label"):
    """Calculate classification metrics."""

    data = prepare_predictions(df, true_col, pred_col)

    if data is None or data.empty:
        return None

    y_true = data["true_label"]
    y_pred = data["predicted_label"]

    return {
        "samples": len(data),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


def calculate_metrics_by_language(df):
    """Calculate metrics separately for each language."""

    if df is None or df.empty:
        return pd.DataFrame()

    required = [
        "true_label",
        "predicted_label",
        "language"
    ]

    if not all(col in df.columns for col in required):
        raise ValueError(f"Missing columns: {required}")

    results = []

    for language, group in df.groupby("language"):

        metrics = calculate_metrics(group)

        if metrics:
            results.append({
                "language": language,
                **metrics
            })

    return pd.DataFrame(results)


def get_classification_report(
    df,
    true_col="true_label",
    pred_col="predicted_label"
):
    """Generate a detailed classification report."""

    data = prepare_predictions(df, true_col, pred_col)

    if data is None or data.empty:
        return pd.DataFrame()

    report = classification_report(
        data["true_label"],
        data["predicted_label"],
        output_dict=True,
        zero_division=0
    )

    return pd.DataFrame(report).transpose()


def get_confusion_matrix(
    df,
    true_col="true_label",
    pred_col="predicted_label"
):
    """Generate confusion matrix and category labels."""

    data = prepare_predictions(df, true_col, pred_col)

    if data is None or data.empty:
        return None, None

    labels = sorted(
        set(data["true_label"]) |
        set(data["predicted_label"])
    )

    matrix = confusion_matrix(
        data["true_label"],
        data["predicted_label"],
        labels=labels
    )

    return matrix, labels


def get_errors(df):
    """Return incorrectly classified examples."""

    data = prepare_predictions(df)

    if data is None or data.empty:
        return pd.DataFrame()

    return data[
        data["true_label"] != data["predicted_label"]
    ].copy()


def compare_models(old_df, multilingual_df):
    """Compare old English predictions with new English predictions."""

    results = []

    if old_df is not None:
        old_metrics = calculate_metrics(
            old_df,
            true_col="label_text",
            pred_col="predicted_label"
        )

        if old_metrics:
            results.append({
                "model": "Original English Model",
                **old_metrics
            })

    if multilingual_df is not None:
        english_df = multilingual_df[
            multilingual_df["language"] == "en"
        ]

        new_metrics = calculate_metrics(english_df)

        if new_metrics:
            results.append({
                "model": "Multilingual Model (English)",
                **new_metrics
            })

    return pd.DataFrame(results)
