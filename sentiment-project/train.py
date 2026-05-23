import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


df = pd.read_csv("Tweets.csv")

print("Columns in dataset:", df.columns)


text_col = "text"
target_col = "airline_sentiment"


df = df.groupby(target_col).apply(lambda x: x.sample(3000, replace=True)).reset_index(drop=True)


def clean(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower()
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text


df['clean_text'] = df[text_col].apply(clean)


tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf.fit_transform(df['clean_text'])
y = df[target_col]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)


pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))


joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print(" Model saved successfully!")