
from src.data_loader import (
    load_old_predictions,
    load_multilingual_predictions,
    load_french_demo,
)

from src.evaluation import (
    calculate_metrics,
    calculate_metrics_by_language,
    get_classification_report,
    get_confusion_matrix,
    get_errors,
    compare_models,
)


old_df = load_old_predictions()
multi_df = load_multilingual_predictions()
french_df = load_french_demo()

print("\n========== OLD MODEL ==========")
print(calculate_metrics(
    old_df,
    true_col="label_text",
    pred_col="predicted_label"
))

print("\n========== MULTILINGUAL MODEL ==========")
print(calculate_metrics(multi_df))

print("\n========== LANGUAGE METRICS ==========")
print(calculate_metrics_by_language(multi_df))

print("\n========== CLASSIFICATION REPORT ==========")
print(get_classification_report(multi_df))

print("\n========== CONFUSION MATRIX ==========")
matrix, labels = get_confusion_matrix(multi_df)
print("Labels:", labels)
print(matrix)

print("\n========== ERRORS ==========")
print(get_errors(multi_df).shape)

print("\n========== MODEL COMPARISON ==========")
print(compare_models(old_df, multi_df))

print("\n========== FRENCH DEMO ==========")
print(calculate_metrics(
    french_df,
    true_col="true_label_demo",
    pred_col="predicted_label"
))
