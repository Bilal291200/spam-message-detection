
import joblib

# Load the trained spam detection model
saved_data = joblib.load("spam_detection_model.pkl")

model = saved_data["model"]
vectorizer = saved_data["vectorizer"]

print("\n========== SPAM MESSAGE DETECTION ==========")

# Get a message from the user
message = input("\nEnter your message: ").strip()

if not message:
    print("Error: Message cannot be empty.")
    raise SystemExit

# Convert message into TF-IDF features
message_vectorized = vectorizer.transform([message])

# Predict the message category
prediction = model.predict(message_vectorized)[0]
probabilities = model.predict_proba(message_vectorized)[0]

# Display prediction
print("\n========== PREDICTION RESULT ==========")

if prediction == "spam":
    print("Result: SPAM MESSAGE")
else:
    print("Result: NOT SPAM")

# Display model confidence for the predicted class
class_index = list(model.classes_).index(prediction)
confidence = probabilities[class_index] * 100

print("Model Confidence:", round(confidence, 2), "%")
