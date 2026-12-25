
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Configure visualization style
sns.set_theme(style="whitegrid")

# Load the SMS dataset
df = pd.read_csv("spam_data.csv")

print("\n========== DATASET OVERVIEW ==========")
print(df.head())
print("\nDataset Shape:", df.shape)

# Check and clean the dataset
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna(subset=["message", "label"])

# Display message categories
print("\n========== MESSAGE DISTRIBUTION ==========")
print(df["label"].value_counts())

# Visualize spam and non-spam messages
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="label")
plt.title("Spam vs Non-Spam Messages")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.show()

# Separate message text and target labels
X = df["message"].astype(str)
y = df["label"].str.lower().str.strip()

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Convert text into numerical TF-IDF features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Train the Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# Evaluate model performance
predictions = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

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

# Save the trained model and text vectorizer
joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer
    },
    "spam_detection_model.pkl"
)

print("\nModel saved successfully!")
print("========== PROJECT TRAINING COMPLETED ==========")
