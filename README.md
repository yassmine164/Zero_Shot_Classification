# Multilingual Zero-Shot Text Classification

A multilingual Natural Language Processing (NLP) project that explores **Zero-Shot Text Classification** using a pretrained Natural Language Inference (NLI) model.

The system classifies news articles into predefined categories without requiring task-specific supervised training. It supports English and Arabic evaluation, with an additional French demonstration.

---

## Project Objectives

- Explore Zero-Shot Learning for text classification.
- Build a multilingual classification pipeline.
- Evaluate model performance across different languages.
- Analyze classification errors and model limitations.
- Develop an interactive dashboard for text prediction and performance analysis.

## Model

**Model:** `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`

The project uses a multilingual model fine-tuned on Natural Language Inference (NLI) datasets.

Zero-Shot Classification allows the model to classify text into candidate categories without training a new classification head on a task-specific labeled dataset.

## Supported Languages

| Language | Code | Evaluation |
|---|---|---|
| English | `en` | 1,000 articles |
| Arabic | `ar` | 1,000 articles |
| French | `fr` | 10 synthetic examples (demonstration only) |

**Important:** French examples are synthetic demonstrations. They are not a representative evaluation dataset, and their results should not be interpreted as real-world model performance.

## Classification Categories

The system predicts one of five news categories:

- Business
- Entertainment
- Politics
- Sport
- Technology

## Experimental Results

The multilingual model was evaluated on 2,000 articles: 1,000 English and 1,000 Arabic.

### Overall Performance

| Metric | Score |
|---|---:|
| Accuracy | 75.90% |
| Macro Precision | 76.61% |
| Macro Recall | 75.74% |
| Macro F1-score | 75.67% |

### Performance by Language

| Metric | English | Arabic |
|---|---:|---:|
| Accuracy | 82.00% | 69.80% |
| Macro Precision | 82.35% | 73.00% |
| Macro Recall | 81.34% | 69.80% |
| Macro F1-score | 81.45% | 69.85% |

These results show different performance levels across the two evaluated languages.

## Project Features

- Multilingual text classification.
- Automatic language detection.
- Manual language selection.
- Custom candidate labels.
- Confidence score visualization.
- Global and language-specific evaluation metrics.
- Confusion matrix and classification report.
- Classification error analysis.
- Interactive Streamlit dashboard.

## Technologies

- **Python**
- **Pandas & NumPy**
- **Scikit-learn**
- **Hugging Face Transformers**
- **PyTorch**
- **Streamlit**
- **Plotly**
- **Matplotlib & Seaborn**
- **Langdetect**
- **Jupyter Notebook**

## Project Structure

```text
Zero_Shot_Classification/
│
├── app.py
├── requirements.txt
├── README.md
│
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Text_Classification.py
│   └── 3_Model_Evaluation.py
│
├── src/
│   ├── data_loader.py
│   ├── evaluation.py
│   └── ui.py
│
├── styles/
│   └── main.css
│
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_...
│   └── ...
│
└── results/
    ├── predictions/
    └── multilingual_zero_shot_results/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yassmine164/Zero_Shot_Classification.git
cd Zero_Shot_Classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** The pretrained model may need to be downloaded from Hugging Face on the first prediction. CPU inference is supported but may take longer.

## 📈 Model Evaluation

The evaluation module provides:

- Global performance metrics.
- Language-specific performance comparison.
- Confusion matrix.
- Classification report.
- Misclassified article analysis.
- Prediction results export.

The project also includes an earlier English-only model for comparison. That comparison is indicative rather than a controlled benchmark because the evaluated datasets and sample sizes differ.

## Limitations

- Performance varies between languages.
- Zero-Shot predictions depend on the candidate labels and hypothesis templates.
- The French dataset is only a small synthetic demonstration.
- CPU inference can be relatively slow.
- The model may produce incorrect predictions when articles contain ambiguous or overlapping topics.

##  Author

**Yassmine Saidani**

Software Engineering Graduate | Data Science & NLP Enthusiast

---

*This project was developed as part of an exploration of multilingual Natural Language Processing and Zero-Shot Learning.*
