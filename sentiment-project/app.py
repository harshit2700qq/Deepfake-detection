import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


def clean(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower()
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text


st.set_page_config(page_title="Sentiment Analyzer", page_icon="💬")


st.title(" Sentiment Analyzer")
st.write("Analyze emotions from text using AI")


user_input = st.text_area("Enter your text here")


if st.button("Analyze Sentiment"):
    if user_input:
        cleaned = clean(user_input)
        vector = vectorizer.transform([cleaned])
        result = model.predict(vector)[0]

        st.markdown("---")

        if result.lower() == "positive":
            st.success("😊 Positive Sentiment")

        elif result.lower() == "negative":
            st.error("😡 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")
    else:
        st.warning("Please enter text")


st.markdown("---")
st.caption(" Built with Machine Learning & Streamlit")