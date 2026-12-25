# Spam Message Detection

## Project Overview
Spam Message Detection is a Machine Learning project that classifies text messages as Spam or Not Spam using Natural Language Processing (NLP).

## Project Objectives
- Analyze SMS messages.
- Clean and prepare text data.
- Convert text into numerical features using TF-IDF.
- Train a Naive Bayes classification model.
- Evaluate model performance.
- Predict whether new messages are spam or legitimate.

## Machine Learning Algorithm
- Multinomial Naive Bayes

## NLP Technique
- TF-IDF (Term Frequency-Inverse Document Frequency)

## Technologies Used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Files
- `spam_data.csv` — SMS dataset.
- `main.py` — Data analysis and model training.
- `predict.py` — Predict new messages.
- `spam_detection_model.pkl` — Saved trained model.
- `requirements.txt` — Project dependencies.

## How to Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the model:

```bash
python main.py
```

Predict a message:

```bash
python predict.py
```

## Dataset
This project uses a small synthetic dataset created for educational purposes.

## Disclaimer
This project is a learning demonstration. Its small dataset is not suitable for reliable real-world spam filtering.

## Author
Bilal