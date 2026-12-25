
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

sns.set_theme(style="whitegrid")

# Load the original SMS Spam Collection dataset
df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

print("\n========== DATASET OVERVIEW ==========")
print(df.head())
print("\nDataset Shape:", df.shape)

# Clean and validate the dataset
df = df.dropna(subset=["label", "message"])
df["label"] = df["label"].str.lower().str.strip()
df["message"] = df["message"].astype(str).str.strip()

df = df[df["label"].isin(["ham", "spam"])]
df = df.drop_duplicates()

print("\n========== MESSAGE DISTRIBUTION ==========")
print(df["label"].value_counts())

# Visualize message distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="label")
plt.title("Spam vs Normal Messages")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.show()

# Separate message text and labels
X = df["message"]
y = df["label"]

# Split data while preserving class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build a complete text classification pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    ("classifier", MultinomialNB(alpha=0.5))
])

# Train the spam detection model
model.fit(X_train, y_train)

# Evaluate predictions on unseen test messages
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Spam", "Spam"],
    zero_division=0
))

# Display confusion matrix
labels = ["ham", "spam"]
cm = confusion_matrix(y_test, predictions, labels=labels)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Spam", "Spam"],
    yticklabels=["Not Spam", "Spam"]
)
plt.title("Spam Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Save the complete trained pipeline
joblib.dump(model, "spam_detection_model.pkl")

print("\nModel saved successfully!")
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))
print("========== TRAINING COMPLETED ==========")
