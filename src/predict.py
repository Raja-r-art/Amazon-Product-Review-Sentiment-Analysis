"""
Prediction / Inference Module
==============================
Load saved model + vectorizer and predict sentiment for new review text.
"""

import joblib
import os
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for resource in ['stopwords', 'wordnet', 'omw-1.4']:
    try:
        nltk.data.find(f'corpora/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
SENTIMENT_LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)


def load_model(model_path=None, vectorizer_path=None):
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "sentiment_model.pkl")
    if vectorizer_path is None:
        vectorizer_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_sentiment(text, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model, vectorizer = load_model()
    cleaned = clean_text(text)
    tfidf = vectorizer.transform([cleaned])
    prediction = model.predict(tfidf)[0]
    probabilities = {}
    if hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(tfidf)[0]
            for idx, p in enumerate(proba):
                probabilities[SENTIMENT_LABELS.get(idx, f"Class {idx}")] = round(float(p) * 100, 2)
        except AttributeError:
            # Model was trained with an older scikit-learn version
            pass
    return {
        "input_text": text,
        "cleaned_text": cleaned,
        "sentiment_id": int(prediction),
        "sentiment_label": SENTIMENT_LABELS.get(prediction, "Unknown"),
        "confidence": max(probabilities.values()) if probabilities else None,
        "probabilities": probabilities
    }


def predict_batch(texts, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model, vectorizer = load_model()
    return [predict_sentiment(t, model, vectorizer) for t in texts]


if __name__ == "__main__":
    print("=" * 50)
    print("  Amazon Review Sentiment Predictor")
    print("=" * 50)
    model, vectorizer = load_model()
    print("Model loaded!\n")
    while True:
        text = input("Enter a review (or 'quit'): ").strip()
        if text.lower() in ('quit', 'exit', 'q'):
            break
        if not text:
            continue
        result = predict_sentiment(text, model, vectorizer)
        print(f"  Sentiment: {result['sentiment_label']}")
        if result['confidence']:
            print(f"  Confidence: {result['confidence']:.1f}%")
        if result['probabilities']:
            for label, prob in result['probabilities'].items():
                print(f"    {label}: {prob:.1f}%")
        print()
