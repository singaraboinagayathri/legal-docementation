# Legal Document Classification with NLP

Classifying legal documents using both traditional machine learning and transformer models. The main project predicts which **European Convention on Human Rights articles were violated** in cases from the **European Court of Human Rights (ECtHR)**, based on the facts of each case. A smaller side experiment applies BERT to **SEC filing type classification** (10-K / 10-Q / 8-K).

> NLP final project, built in Python with Hugging Face Transformers, PyTorch and scikit-learn.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Approach](#approach)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Experiment 2: SEC Filings Classification](#experiment-2-sec-filings-classification)
- [Status and Future Work](#status-and-future-work)
- [Tech Stack](#tech-stack)
- [Author](#author)

---

## Overview

Legal texts are long, formal and domain-specific, which makes them hard for general-purpose NLP models. This project explores two ways of handling that:

1. **LegalBERT** (`nlpaueb/legal-bert-base-uncased`), a BERT model pre-trained on legal text, fine-tuned for multi-label classification.
2. **TF-IDF + Linear SVM**, a classic baseline for comparison.

Each ECtHR case can violate **several articles at once**, so the task is framed as **multi-label classification**: the model outputs a set of violated articles per case, not a single class.

## Dataset

- **ECtHR Cases** from Hugging Face: [`ecthr_cases`](https://huggingface.co/datasets/ecthr_cases) (also available as `nlpaueb/ecthr_cases`)
- Each example contains the **facts** of the case (a list of paragraphs) and the **violated articles** (labels).
- Splits used: `train`, `validation`, `test`.

Article labels are mapped to human-readable descriptions, for example:

| Article | Description |
|---------|-------------|
| 2 | Right to life |
| 3 | Prohibition of torture |
| 5 | Right to liberty and security |
| 6 | Right to a fair trial |
| 8 | Right to respect for private and family life |
| 10 | Freedom of expression |
| P1-1 | Protection of property |

## Approach

### Pipeline

1. **Load data** from Hugging Face `datasets`.
2. **Build label mappings** (article to index and back).
3. **Preprocess**: join fact paragraphs into one document, lowercase, strip punctuation and extra whitespace.
4. **Encode labels** as multi-hot vectors.
5. **Model A, LegalBERT**: tokenize (max length 512), fine-tune with the Hugging Face `Trainer`, predict with a sigmoid and a probability threshold.
6. **Model B, TF-IDF + SVM**: `TfidfVectorizer` (10,000 features, English stop words) feeding a `MultiOutputClassifier(LinearSVC)`.
7. **Inference helper** (`predict_articles` / `create_inference_pipeline`) that returns the predicted articles and descriptions from both models for any new case text.
8. **Visualizations**: label distribution of the top 15 articles and a model comparison chart.

### Why two models?

| | LegalBERT | TF-IDF + SVM |
|---|---|---|
| Type | Transformer, pre-trained on legal text | Sparse bag-of-words |
| Context understanding | Contextual | None (word frequencies only) |
| Training cost | High (GPU recommended) | Very low |
| Role here | Main model | Baseline |

## Project Structure

```
.
├── NLP_FINAL_PROJECT_CODE.ipynb   # Full notebook (ECtHR pipeline + SEC filings experiment)
├── README.md
└── (generated when you run it)
    ├── legal_bert_ecthr/          # Fine-tuned LegalBERT + tokenizer
    ├── tfidf_vectorizer.joblib
    ├── svm_model.joblib
    ├── article_mappings.joblib
    ├── article_distribution.png
    └── model_performance.png
```

## Getting Started

### Prerequisites

- Python 3.9+
- A GPU is strongly recommended for LegalBERT (Google Colab works well)

### Installation

```bash
git clone https://github.com/singaraboinagayathri/legal-docementation.git
cd legal-docementation

pip install pandas numpy matplotlib seaborn scikit-learn nltk joblib \
            torch transformers datasets
```

## Usage

Open the notebook and run the cells in order:

```bash
jupyter notebook NLP_FINAL_PROJECT_CODE.ipynb
```

Or upload it to [Google Colab](https://colab.research.google.com/) and select a GPU runtime.

To keep training fast, the notebook uses a **subset of 1,000 training documents** (with proportionally smaller validation and test sets). Increase `sample_size` to train on more data.

### Predicting on a new case

```python
result = inference_pipeline("Text of the case facts goes here ...")

print(result["LegalBERT"])    # [(article, description), ...]
print(result["TF-IDF+SVM"])
```

## Experiment 2: SEC Filings Classification

The notebook also contains a smaller experiment that fine-tunes `bert-base-uncased` to classify SEC filings into **10-K** (annual report), **10-Q** (quarterly report) and **8-K** (current report). It uses a **tiny hand-written dataset of six sentences** to demonstrate the fine-tuning workflow (label encoding, tokenization, `Trainer`, metrics). It is a proof of concept, not a benchmark. A real version would need a proper SEC filings corpus.

## Status and Future Work

This was built as a course project, and there is room to grow:

- [ ] Report real evaluation metrics (per-label precision, recall, F1; micro and macro averages) for both models. The comparison chart in the notebook uses placeholder values.
- [ ] Train on the full dataset for more epochs instead of a 1,000-document subset.
- [ ] Handle long documents better than 512-token truncation (for example hierarchical BERT or chunking).
- [ ] Use a multi-label-appropriate metric such as macro-F1 rather than exact-match accuracy.
- [ ] Replace the toy SEC data with a real filings dataset.
- [ ] Add a small demo app (Streamlit or Gradio) for trying out predictions.

## Tech Stack

Python · PyTorch · Hugging Face Transformers and Datasets · scikit-learn · NLTK · pandas · NumPy · Matplotlib · Seaborn

## Acknowledgements

- [ECtHR Cases dataset](https://huggingface.co/datasets/ecthr_cases) (Chalkidis et al.)
- [LegalBERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased) by the NLP group at Athens University of Economics and Business

## Author

**Singaraboina Gayathri**
GitHub: [@singaraboinagayathri](https://github.com/singaraboinagayathri)

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
