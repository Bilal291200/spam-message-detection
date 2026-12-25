
import joblib

# Load the complete trained classification pipeline
model = joblib.load("spam_detection_model.pkl")

print("\n========== SPAM MESSAGE DETECTION ==========")

while True:
    message = input("\nEnter your message (or type exit): ").strip()

    if message.lower() == "exit":
        print("\nSpam detection program closed.")
        break

    if not message:
        print("Please enter a valid message.")
        continue

    # Predict the message category
    prediction = model.predict([message])[0]

    # Calculate prediction probabilities
    probabilities = model.predict_proba([message])[0]
    class_index = list(model.classes_).index(prediction)
    confidence = probabilities[class_index] * 100

    print("\n========== PREDICTION RESULT ==========")

    if prediction == "spam":
        print("Result: SPAM MESSAGE")
    else:
        print("Result: NOT SPAM")

    print("Model Confidence:", round(confidence, 2), "%")
