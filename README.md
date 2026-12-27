# Diabetes Risk Prediction & Analytics Web App

An end-to-end machine learning project and web application that analyzes patient health records, compares three classification models, and serves real-time diabetes risk predictions with interactive EDA and evaluation charts.

---

## Overview

Using the `diabetes_prediction_dataset.csv` dataset (cleaned from **100,000** rows down to **96,146** unique records), the pipeline in `train_and_save.py` covers:

1. **Data Cleaning & Preprocessing** — Removing duplicates/noise, encoding categorical features (`encoders.pkl`), and scaling numerical inputs (`scaler.pkl`).
2. **Model Comparison & Selection** — Training and evaluating `XGBClassifier`, `LogisticRegression`, and `RandomForestClassifier`, selecting **XGBClassifier** as the best-performing model.
3. **Artifact Serialization** — Persisting the trained model (`diabetes_model.pkl`), encoders, scaler, and `metadata.pkl` alongside `report_summary.txt` and evaluation charts in `static/charts/`.
4. **Web Interface** — Serving predictions and visual analytics through `app.py` and `templates/index.html`.

---

## Model Performance

Selected Model: **XGBClassifier**

| Metric | Value |
| :--- | :--- |
| **Cleaned Dataset Size** | 96,146 rows (from 100,000 raw rows) |
| **Accuracy** | 96.99% |
| **ROC-AUC** | 0.9756 |
| **F1-Score (Class 1 / Positive)** | 80.39% |

---

## Project Structure

```text
diabetes-prediction-ml/
├── app.py                                      # Web application entrypoint
├── train_and_save.py                           # End-to-end cleaning, training & export pipeline
├── diabetes_prediction_dataset.csv             # Raw Kaggle diabetes dataset
├── diabetes_model.pkl                          # Serialized XGBClassifier model
├── encoders.pkl                                # Fitted categorical encoders
├── scaler.pkl                                  # Fitted feature scaler
├── metadata.pkl                                # Training metadata & feature schema
├── report_summary.txt                          # Evaluation metrics summary
├── Snippets_Importing_libraries.ipynb          # Exploratory notebook
├── templates/
│   └── index.html                              # Web UI template
└── static/
    └── charts/
        ├── c1.png ... c9.png                   # EDA & feature analysis charts
        ├── cm_LogisticRegression.png           # Logistic Regression confusion matrix
        ├── cm_RandomForestClassifier.png       # Random Forest confusion matrix
        └── cm_XGBClassifier.png                # XGBoost confusion matrix
```

---

## Confusion Matrices

| XGBoost (Selected) | Random Forest | Logistic Regression |
| :---: | :---: | :---: |
| ![XGBoost CM](static/charts/cm_XGBClassifier.png) | ![Random Forest CM](static/charts/cm_RandomForestClassifier.png) | ![Logistic Regression CM](static/charts/cm_LogisticRegression.png) |

---

## Getting Started

### 1. Clone & Set Up Environment

```bash
git clone [https://github.com/M0stafa-Ai-dev/diabetes-prediction-ml.git](https://github.com/M0stafa-Ai-dev/diabetes-prediction-ml.git)
cd diabetes-prediction-ml

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Re-train & Export Artifacts (Optional)

```bash
python train_and_save.py
```

### 3. Run the Web App

```bash
python app.py
```

Then open your browser at the local address printed in the terminal (e.g., `http://127.0.0.1:5000`).
