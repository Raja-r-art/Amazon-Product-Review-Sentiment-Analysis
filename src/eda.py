"""
EDA & Visualization Module
==========================
Generates comprehensive exploratory data analysis plots for Amazon product reviews.
Outputs all figures to ../outputs/eda/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import os
import warnings
warnings.filterwarnings('ignore')

# ── Style Configuration ──────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams.update({
    'figure.figsize': (12, 6),
    'axes.titlesize': 16,
    'axes.labelsize': 13,
    'font.size': 11,
    'figure.dpi': 150,
})

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "eda")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_fig(name):
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved: {path}")


# ── 1. Rating / Score Distribution ───────────────────────────────────
def plot_score_distribution(df):
    print("\n📊 1/8 — Score Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    counts = df['Score'].value_counts().sort_index()
    colors = sns.color_palette("coolwarm", n_colors=5)
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_xlabel("Review Score (1–5)")
    axes[0].set_ylabel("Number of Reviews")
    axes[0].set_title("Rating Distribution (Bar)")
    for i, v in enumerate(counts.values):
        axes[0].text(counts.index[i], v + 1000, f"{v:,}", ha='center', fontsize=9)

    # Pie chart
    axes[1].pie(counts.values, labels=[f"⭐ {i}" for i in counts.index],
                autopct='%1.1f%%', colors=colors, startangle=140,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
    axes[1].set_title("Rating Distribution (Pie)")
    save_fig("01_score_distribution")


# ── 2. Sentiment Distribution ────────────────────────────────────────
def plot_sentiment_distribution(df):
    print("📊 2/8 — Sentiment Distribution")
    labels_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    df['Sentiment_Label'] = df['Sentiment'].map(labels_map)

    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {'Negative': '#e74c3c', 'Neutral': '#f39c12', 'Positive': '#27ae60'}
    order = ['Negative', 'Neutral', 'Positive']
    sns.countplot(data=df, x='Sentiment_Label', order=order, palette=palette, ax=ax,
                  edgecolor='black', linewidth=0.5)
    ax.set_title("Sentiment Class Distribution")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")

    for p in ax.patches:
        ax.annotate(f'{int(p.get_height()):,}',
                     (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='bottom', fontsize=11, fontweight='bold')
    save_fig("02_sentiment_distribution")


# ── 3. Review Length Analysis ─────────────────────────────────────────
def plot_review_length(df):
    print("📊 3/8 — Review Length Analysis")
    df['Review_Length'] = df['Text'].astype(str).apply(len)
    df['Word_Count'] = df['Text'].astype(str).apply(lambda x: len(x.split()))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Character length
    axes[0].hist(df['Review_Length'].clip(upper=3000), bins=80, color='#3498db',
                 edgecolor='black', linewidth=0.3, alpha=0.85)
    axes[0].set_title("Distribution of Review Length (chars)")
    axes[0].set_xlabel("Character Count")
    axes[0].set_ylabel("Frequency")
    axes[0].axvline(df['Review_Length'].median(), color='red', linestyle='--',
                    label=f"Median: {df['Review_Length'].median():.0f}")
    axes[0].legend()

    # Word count
    axes[1].hist(df['Word_Count'].clip(upper=500), bins=80, color='#9b59b6',
                 edgecolor='black', linewidth=0.3, alpha=0.85)
    axes[1].set_title("Distribution of Review Length (words)")
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Frequency")
    axes[1].axvline(df['Word_Count'].median(), color='red', linestyle='--',
                    label=f"Median: {df['Word_Count'].median():.0f}")
    axes[1].legend()
    save_fig("03_review_length")


# ── 4. Review Length by Sentiment ─────────────────────────────────────
def plot_length_by_sentiment(df):
    print("📊 4/8 — Review Length by Sentiment")
    df['Word_Count'] = df['Text'].astype(str).apply(lambda x: len(x.split()))
    labels_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    df['Sentiment_Label'] = df['Sentiment'].map(labels_map)

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = {'Negative': '#e74c3c', 'Neutral': '#f39c12', 'Positive': '#27ae60'}
    sns.boxplot(data=df, x='Sentiment_Label', y='Word_Count',
                order=['Negative', 'Neutral', 'Positive'],
                palette=palette, ax=ax, showfliers=False)
    ax.set_title("Review Word Count by Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Word Count")
    save_fig("04_length_by_sentiment")


# ── 5. Word Clouds ───────────────────────────────────────────────────
def plot_word_clouds(df):
    print("📊 5/8 — Word Clouds (per sentiment)")
    labels_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    colors_map = {0: 'Reds', 1: 'Oranges', 2: 'Greens'}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for sentiment_val, ax in zip([0, 1, 2], axes):
        text = " ".join(df[df['Sentiment'] == sentiment_val]['Cleaned_Text'].dropna().astype(str).values[:50000])
        if not text.strip():
            ax.set_title(f"{labels_map[sentiment_val]} — No Data")
            ax.axis('off')
            continue
        wc = WordCloud(width=800, height=400, max_words=150,
                       background_color='white', colormap=colors_map[sentiment_val],
                       contour_width=1, contour_color='grey').generate(text)
        ax.imshow(wc, interpolation='bilinear')
        ax.set_title(f"{labels_map[sentiment_val]} Reviews", fontsize=15, fontweight='bold')
        ax.axis('off')
    save_fig("05_word_clouds")


# ── 6. Top N-grams ──────────────────────────────────────────────────
def plot_top_ngrams(df, n=2, top_k=20):
    print(f"📊 6/8 — Top {top_k} {n}-grams")
    from sklearn.feature_extraction.text import CountVectorizer

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    labels_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    palette_map = {0: 'Reds_r', 1: 'Oranges_r', 2: 'Greens_r'}

    for sentiment_val, ax in zip([0, 1, 2], axes):
        texts = df[df['Sentiment'] == sentiment_val]['Cleaned_Text'].dropna().astype(str).values[:50000]
        if len(texts) == 0:
            continue
        vec = CountVectorizer(ngram_range=(n, n), max_features=top_k)
        bag = vec.fit_transform(texts)
        sum_words = bag.sum(axis=0)
        words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
        words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)[:top_k]

        ngrams, counts = zip(*words_freq)
        y_pos = range(len(ngrams))
        ax.barh(y_pos, counts, color=sns.color_palette(palette_map[sentiment_val], top_k))
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ngrams, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{labels_map[sentiment_val]} — Top {n}-grams", fontweight='bold')
        ax.set_xlabel("Frequency")
    save_fig(f"06_top_{n}grams")


# ── 7. Reviews Over Time ────────────────────────────────────────────
def plot_reviews_over_time(df):
    print("📊 7/8 — Reviews Over Time")
    if 'Time' not in df.columns:
        print("  ⚠️ 'Time' column missing, skipping.")
        return

    df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
    df_time = df.dropna(subset=['Time']).copy()
    df_time['YearMonth'] = df_time['Time'].dt.to_period('M')
    monthly = df_time.groupby('YearMonth').size()

    fig, ax = plt.subplots(figsize=(14, 5))
    monthly.plot(kind='line', ax=ax, color='#2c3e50', linewidth=1.5)
    ax.fill_between(range(len(monthly)), monthly.values, alpha=0.15, color='#3498db')
    ax.set_title("Number of Reviews Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Review Count")
    save_fig("07_reviews_over_time")


# ── 8. Correlation Heatmap ───────────────────────────────────────────
def plot_correlation(df):
    print("📊 8/8 — Correlation Heatmap")
    df['Review_Length'] = df['Text'].astype(str).apply(len)
    df['Word_Count'] = df['Text'].astype(str).apply(lambda x: len(x.split()))

    numeric_cols = ['Score', 'Sentiment', 'HelpfulnessNumerator',
                    'HelpfulnessDenominator', 'Review_Length', 'Word_Count']
    cols_present = [c for c in numeric_cols if c in df.columns]
    corr = df[cols_present].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    save_fig("08_correlation_heatmap")


# ── Main ─────────────────────────────────────────────────────────────
def run_eda(data_path=None):
    if data_path is None:
        data_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "cleaned_reviews.csv")

    print("=" * 60)
    print("  📈 Amazon Product Review — Exploratory Data Analysis")
    print("=" * 60)

    print(f"\nLoading data from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}\n")

    # Quick stats
    print("── Quick Statistics ────────────────────────────")
    print(f"  Total reviews   : {len(df):,}")
    print(f"  Unique products : {df['ProductId'].nunique():,}" if 'ProductId' in df.columns else "")
    print(f"  Unique users    : {df['UserId'].nunique():,}" if 'UserId' in df.columns else "")
    print(f"  Score range     : {df['Score'].min()} – {df['Score'].max()}")
    print(f"  Avg score       : {df['Score'].mean():.2f}")
    print()

    plot_score_distribution(df)
    plot_sentiment_distribution(df)
    plot_review_length(df)
    plot_length_by_sentiment(df)
    plot_word_clouds(df)
    plot_top_ngrams(df, n=2, top_k=20)
    plot_reviews_over_time(df)
    plot_correlation(df)

    print("\n" + "=" * 60)
    print(f"  ✅ All EDA plots saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    run_eda()
