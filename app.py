import streamlit as st
import joblib
import nltk, re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# ----- BACKGROUND IMAGE FUNCTION -----
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url('https://png.pngtree.com/png-vector/20250825/ourlarge/pngtree-floating-ice-land-with-polar-bears-on-white-background-png-image_17190970.webp')
        background-size: cover;
        background-position: center;
    }}
    </style>
    """, unsafe_allow_html=True)



# Download nltk resources (first run only)
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)

# Load your model/vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")
# vectorizer =TfidfVectorizer(ngram_range=(1,2), max_features=106)
model = joblib.load("sentiment_model.pkl")

label_mapping = {"Positive": "😀 Positive", "Neutral": "🙂 Neutral", "Negative": "😡 Negative"}

st.title("🎯 Senticore - Sentiment Analysis")

# --- Single Review Prediction ---
st.header("Single Review Prediction")
user_input = st.text_area("Enter a review:")

if st.button("Predict Sentiment"):
    if user_input.strip():
        processed = preprocess_text(user_input)
        vect = vectorizer.transform([processed])
        pred = model.predict(vect)[0]
        st.success(f"Prediction: {label_mapping[pred]}")
    else:
        st.warning("Please enter some text.")

# --- Batch Prediction from CSV ---
st.header("Batch Prediction (Upload CSV)")
uploaded_file = st.file_uploader("Upload a CSV file with a column named 'review_text'", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if "review_text" in df.columns:
        df["Processed"] = df["review_text"].apply(preprocess_text)
        df["Predicted"] = model.predict(vectorizer.transform(df["Processed"]))
        df["Predicted"] = df["Predicted"].map(label_mapping)
        st.write(df[["review_text", "Predicted"]])
    else:
        st.error("CSV must have a column named 'review_text'.")
import streamlit as st
import joblib
import nltk
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import base64

