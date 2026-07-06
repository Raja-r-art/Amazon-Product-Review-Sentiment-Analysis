"""
Hyperparameter Tuning Module
==============================
Uses GridSearchCV to find optimal hyperparameters for the top models.
Results saved to ../outputs/tuning/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
import os
import time
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "processed", "cleaned_reviews.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs", "tuning")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Parameter Grids ─────────────────────────────────────────────────
PARAM_GRIDS = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "C": [0.1, 1.0, 5.0, 10.0],
            "penalty": ["l2"],
            "solver": ["lbfgs", "saga"],
        }
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [30, 50],
        }
    },
    "LinearSVC": {
        "model": LinearSVC(max_iter=2000, random_state=42),
        "params": {
            "C": [0.1, 0.5, 1.0, 5.0],
            "loss": ["hinge", "squared_hinge"],
        }
    },
}


def run_tuning(sample_size=30000):
    print("=" * 60)
    print("  Hyperparameter Tuning (GridSearchCV)")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Cleaned_Text"])
    df = df[df["Cleaned_Text"].str.strip() != ""]

    # Sample for speed
    if len(df) > sample_size:
        print(f"Sampling {sample_size:,} rows for faster tuning...")
        df = df.sample(n=sample_size, random_state=42)

    X = df["Cleaned_Text"]
    y = df["Sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Vectorizing...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    all_results = []
    best_overall_score = 0
    best_overall_model = None
    best_overall_name = ""

    for name, config in PARAM_GRIDS.items():
        print(f"\n{'-'*50}")
        print(f"Tuning: {name}")
        print(f"Parameter grid: {config['params']}")

        start = time.time()
        grid = GridSearchCV(
            config["model"], config["params"],
            cv=3, scoring="f1_weighted", n_jobs=-1, verbose=1
        )
        grid.fit(X_train_tfidf, y_train)
        elapsed = time.time() - start

        # Evaluate best estimator on test set
        y_pred = grid.best_estimator_.predict(X_test_tfidf)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        print(f"\n  Best Params  : {grid.best_params_}")
        print(f"  Best CV Score: {grid.best_score_:.4f}")
        print(f"  Test Accuracy: {acc:.4f}")
        print(f"  Test F1      : {f1:.4f}")
        print(f"  Time         : {elapsed:.1f}s")
        print(classification_report(y_test, y_pred,
              target_names=['Negative', 'Neutral', 'Positive']))

        all_results.append({
            "Model": name,
            "Best_Params": str(grid.best_params_),
            "CV_F1": round(grid.best_score_, 4),
            "Test_Accuracy": round(acc, 4),
            "Test_F1": round(f1, 4),
            "Time_s": round(elapsed, 1),
        })

        if f1 > best_overall_score:
            best_overall_score = f1
            best_overall_model = grid.best_estimator_
            best_overall_name = name

    # Save results
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(os.path.join(OUTPUT_DIR, "tuning_results.csv"), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("viridis", len(all_results))
    bars = ax.barh(df_results['Model'], df_results['Test_F1'],
                   color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xlim(0, 1)
    ax.set_title("Tuned Model F1 Scores", fontweight='bold', fontsize=14)
    ax.set_xlabel("Weighted F1 Score")
    for bar, val in zip(bars, df_results['Test_F1']):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "tuning_comparison.png"), dpi=150)
    plt.close()

    # Save best tuned model
    print(f"\n{'='*60}")
    print(f"  Best Tuned Model: {best_overall_name} (F1={best_overall_score:.4f})")
    print(f"{'='*60}")
    joblib.dump(best_overall_model, os.path.join(MODEL_SAVE_DIR, "best_tuned_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_SAVE_DIR, "best_tuned_vectorizer.pkl"))
    print(f"Saved to {MODEL_SAVE_DIR}")


if __name__ == "__main__":
    run_tuning()
