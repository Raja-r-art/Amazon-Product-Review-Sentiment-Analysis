import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def load_data(path):
    return pd.read_csv(path)

def basic_cleaning(df):
    df = df.drop_duplicates()
    df = df.dropna(subset=['Text'])
    df['Time'] = pd.to_datetime(df['Time'], unit='s')
    return df

def create_sentiment_label(df):
    def sentiment(score):
        if score <= 2:
            return 0
        elif score == 3:
            return 1
        else:
            return 2
    df['Sentiment'] = df['Score'].apply(sentiment)
    return df

def text_cleaning(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)

    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]

    return " ".join(words)

def preprocess_text_column(df):
    print("Cleaning text... this may take some time ⏳")
    df['Cleaned_Text'] = df['Text'].apply(text_cleaning)
    return df

def save_processed(df, path):
    df.to_csv(path, index=False)

if __name__ == "__main__":

    df = load_data("../data/raw/Reviews.csv")
    df = basic_cleaning(df)
    df = create_sentiment_label(df)
    df = preprocess_text_column(df)

    save_processed(df, "../data/processed/cleaned_reviews.csv")

    print("✅ Preprocessing Completed!")
