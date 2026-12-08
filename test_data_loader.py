
from src.data_loader import (
    load_old_predictions,
    load_multilingual_predictions,
    load_language_metrics,
    load_global_metrics,
    load_classification_errors,
    load_french_demo,
)

files = {
    "Old predictions": load_old_predictions(),
    "Multilingual predictions": load_multilingual_predictions(),
    "Language metrics": load_language_metrics(),
    "Global metrics": load_global_metrics(),
    "Classification errors": load_classification_errors(),
    "French demo": load_french_demo(),
}

for name, df in files.items():
    if df is not None:
        print(f"\n{name}: {df.shape}")
        print("Columns:", df.columns.tolist())
    else:
        print(f"\n{name}: NOT FOUND")
