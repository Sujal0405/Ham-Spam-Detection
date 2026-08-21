from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
import streamlit as st
import pickle
import joblib
import pandas as pd
from annotated_text import annotated_text
import streamlit_shadcn_ui as ui
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

# Load model and vectorizer
model = joblib.load('spam_model_detection/spam_ham_model.pkl')
vectorizer = joblib.load('spam_model_detection/vectorizer.pkl')

st.title("📱 SMS Spam Detector")

message = st.text_area(
    "Enter your SMS message:"
)

print("Message entered:", type(message))
message = str(message).lower()  # Ensure message is a string

ps = PorterStemmer()
y = []
for i in message.split():
    y.append(ps.stem(i))
message = " ".join(y)

print("Message reentered:", type(message))

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        # Convert message using saved BoW vectorizer
        message_vector = vectorizer.transform([message])

        # Predict
        prediction = model.predict(message_vector)[0]

        if prediction == 1:
            st.error("🚨 SPAM MESSAGE")
            label = "spam"
        else:
            st.success("✅ HAM MESSAGE")
            label = "ham"


