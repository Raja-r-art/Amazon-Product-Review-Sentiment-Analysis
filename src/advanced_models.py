"""
Advanced Models Module
=======================
Train and compare multiple ML models for sentiment analysis:
- Logistic Regression (baseline)
- Random Forest
- Support Vector Machine (LinearSVC)
- Gradient Boosting
- Multinomial Naive Bayes

Results are saved to ../outputs/model_comparison/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (classification_report, accuracy_score,
                             confusion_matrix, f1_score)
import joblib
import os
import time
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "processed", "cleaned_reviews.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs", "model_comparison")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=30, n_jobs=-1, random_state=42),
    "LinearSVC": LinearSVC(max_iter=2000, C=1.0, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, max_depth=6, random_state=42),
    "Multinomial NB": MultinomialNB(alpha=1.0),
}


def load_and_prepare(sample_size=50000):
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Cleaned_Text"])
    df = df[df["Cleaned_Text"].str.strip() != ""]

    # Sample for faster training
    if len(df) > sample_size:
        print(f"Sampling {sample_size:,} rows from {len(df):,} for faster training...")
        df = df.sample(n=sample_size, random_state=42)

    X = df["Cleaned_Text"]
    y = df["Sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    print("Vectorizing with TF-IDF (max 5,000 features)...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer


def train_and_evaluate(X_train, X_test, y_train, y_test):
    results = []
    best_acc = 0
    best_model_name = ""
    best_model = None

    for name, model in MODELS.items():
        print(f"\n{'─'*50}")
        print(f"Training: {name}")
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1 Score : {f1:.4f}")
        print(f"  Time     : {train_time:.1f}s")
        print(classification_report(y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive']))

        results.append({
            "Model": name, "Accuracy": acc, "F1_Score": f1,
            "Train_Time_s": round(train_time, 2)
        })

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = model

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Neg', 'Neu', 'Pos'],
                    yticklabels=['Neg', 'Neu', 'Pos'], ax=ax)
        ax.set_title(f"{name} — Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"cm_{name.replace(' ', '_').lower()}.png"), dpi=150)
        plt.close()

    return results, best_model_name, best_model


def plot_comparison(results):
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = sns.color_palette("viridis", len(results))

    # Accuracy comparison
    bars = axes[0].barh(df_res['Model'], df_res['Accuracy'], color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_xlim(0, 1)
    axes[0].set_title("Model Accuracy Comparison", fontweight='bold')
    axes[0].set_xlabel("Accuracy")
    for bar, val in zip(bars, df_res['Accuracy']):
        axes[0].text(val + 0.005, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va='center', fontsize=10)

    # Training time
    bars2 = axes[1].barh(df_res['Model'], df_res['Train_Time_s'], color=colors, edgecolor='black', linewidth=0.5)
    axes[1].set_title("Training Time Comparison", fontweight='bold')
    axes[1].set_xlabel("Time (seconds)")
    for bar, val in zip(bars2, df_res['Train_Time_s']):
        axes[1].text(val + 0.5, bar.get_y() + bar.get_height()/2, f"{val:.1f}s", va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison chart saved to {OUTPUT_DIR}")


def run_advanced_models():
    print("=" * 60)
    print("  Advanced Model Training & Comparison")
    print("=" * 60)

    X_train, X_test, y_train, y_test, vectorizer = load_and_prepare()
    results, best_name, best_model = train_and_evaluate(X_train, X_test, y_train, y_test)
    plot_comparison(results)

    # Save the best model
    print(f"\n🏆 Best Model: {best_name}")
    joblib.dump(best_model, os.path.join(MODEL_SAVE_DIR, "best_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_SAVE_DIR, "best_vectorizer.pkl"))
    print(f"Saved best model and vectorizer to {MODEL_SAVE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_advanced_models()
