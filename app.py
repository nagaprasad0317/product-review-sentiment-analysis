import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import streamlit as st

# Page title and header
st.set_page_config(
    page_title="Product Review Sentiment Analyzer", page_icon="💬"
)
st.title("Product Review Sentiment Analyzer")
st.write(
    "Type a product review below to predict whether the sentiment is"
    " **Positive**, **Negative**, or **Neutral**."
)

stop_words = set(ENGLISH_STOP_WORDS)


def clean_text(text):
  text = str(text).lower()
  text = re.sub(r"[^a-z\s]", " ", text)
  words = [w for w in text.split() if w not in stop_words]
  return " ".join(words)


# Load saved model and vectorizer once and cache them for speed
@st.cache_resource
def load_artifacts():
  loaded_model = joblib.load("model.joblib")
  loaded_vectorizer = joblib.load("vectorizer.joblib")
  return loaded_model, loaded_vectorizer


model, vectorizer = load_artifacts()

# Text input box for the user
user_review = st.text_area(
    "Enter a product review:",
    placeholder="Example: The cooler cools quickly and is great for the price!",
)

# Predict when the button is clicked
if st.button("Analyze Sentiment"):
  if user_review.strip() == "":
    st.warning("Please type a review first.")
  else:
    cleaned = clean_text(user_review)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    confidence = max(model.predict_proba(vec)[0]) * 100

    st.success(f"**Predicted Sentiment:** {prediction.upper()}")
    st.info(f"**Confidence:** {confidence:.2f}%")