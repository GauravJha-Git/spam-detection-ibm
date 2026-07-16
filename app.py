import streamlit as st
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import joblib
import os

# Download necessary NLTK data for stopwords
nltk.download('stopwords', quiet=True)

# Load the saved model and vectorizer
model_path = os.path.join('models', 'spam_model.pkl')
vectorizer_path = os.path.join('models', 'vectorizer.pkl')

try:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
except FileNotFoundError:
    st.error("Saved model or vectorizer not found. Please run 'python train.py' first.")
    st.stop()

# Set up preprocessing tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Convert text to lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove stopwords and apply Porter Stemming
    words = text.split()
    processed_words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(processed_words)

# Streamlit Interface
st.title("Spam Detection using Naive Bayes")

# Text area for entering a message
message = st.text_area("Enter a message:")

# Predict button
if st.button("Predict"):
    if message.strip():
        # Preprocess the entered message
        processed_message = preprocess_text(message)
        
        # Convert it using the saved vectorizer
        vectorized_message = vectorizer.transform([processed_message])
        
        # Predict using the trained model
        prediction = model.predict(vectorized_message)[0]
        
        # Display output
        if prediction == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Ham (Not Spam)")
    else:
        st.warning("Please enter a message to predict.")
