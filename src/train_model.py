import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Create directory if not exists
os.makedirs("data/processed", exist_ok=True)

# 1️⃣ Load processed data
df = pd.read_csv("../data/processed/cleaned_reviews.csv")

# Remove missing text
df = df.dropna(subset=["Cleaned_Text"])

# Remove empty strings
df = df[df["Cleaned_Text"].str.strip() != ""]

# 2️⃣ Features and labels
X = df["Cleaned_Text"]
y = df["Sentiment"]

# 3️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ✅ Save train and test CSVs
train_df = pd.DataFrame({
    "Cleaned_Text": X_train,
    "Sentiment": y_train
})

test_df = pd.DataFrame({
    "Cleaned_Text": X_test,
    "Sentiment": y_test
})

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("[OK] Train and Test CSV files saved!")

# 4️⃣ TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5️⃣ Train model with balanced class weights to fix imbalance
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_tfidf, y_train)

# 6️⃣ Predictions
y_pred = model.predict(X_test_tfidf)

# 7️⃣ Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 8️⃣ Save model and vectorizer
joblib.dump(model, "data/processed/sentiment_model.pkl")
joblib.dump(vectorizer, "data/processed/tfidf_vectorizer.pkl")

print("[OK] Model training completed!")