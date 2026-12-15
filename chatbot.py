
import json
import random
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# STEP 1: Load the dataset

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# STEP 2: Prepare training data

patterns = []
labels = []

for intent in data["intents"]:

    for pattern in intent["patterns"]:

        patterns.append(pattern)
        labels.append(intent["tag"])


# STEP 3: Convert text into numbers

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(patterns)


# STEP 4: Train Machine Learning model

model = LogisticRegression(max_iter=1000)

model.fit(X, labels)


# STEP 5: Store chatbot responses

responses = {}

for intent in data["intents"]:

    responses[intent["tag"]] = intent["responses"]


# STEP 6: Create chatbot response function

def get_response(user_message):

    if not user_message.strip():
        return "Please enter a message."

    # Convert user message into numbers
    user_vector = vectorizer.transform([user_message])

    # Predict intent probabilities
    probabilities = model.predict_proba(user_vector)[0]

    best_index = probabilities.argmax()

    confidence = probabilities[best_index]

    predicted_intent = model.classes_[best_index]

    # Handle unknown questions
    if confidence < 0.35:

        return (
            "Sorry, I don't understand. "
            "Please ask me about AI, Python "
            "or Machine Learning."
        )

    # Select suitable response
    answer = random.choice(
        responses[predicted_intent]
    )

    return answer


# STEP 7: Run chatbot in terminal

if __name__ == "__main__":

    print("Welcome to AI Chatbot!")

    print("Type 'exit' to close the chatbot.")

    while True:

        user_input = input("You: ")

        if user_input.lower().strip() == "exit":

            print("Bot: Goodbye!")

            break

        response = get_response(user_input)

        print("Bot:", response)
