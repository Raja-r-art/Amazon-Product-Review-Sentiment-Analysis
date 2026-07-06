"""
Streamlit Web App for Amazon Review Sentiment Analysis
=======================================================
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_sentiment, predict_batch, load_model, clean_text

# ── Page Config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Amazon Review Sentiment Analyzer",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF9900, #FF6600);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border-left: 5px solid #28a745;
        padding: 1rem; border-radius: 8px; margin: 0.5rem 0;
    }
    .sentiment-neutral {
        background: linear-gradient(135deg, #fff3cd, #ffeeba);
        border-left: 5px solid #ffc107;
        padding: 1rem; border-radius: 8px; margin: 0.5rem 0;
    }
    .sentiment-negative {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border-left: 5px solid #dc3545;
        padding: 1rem; border-radius: 8px; margin: 0.5rem 0;
    }
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Load Model (cached) ─────────────────────────────────────────────
@st.cache_resource
def get_model():
    return load_model()


# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/a/a9/Amazon_logo.svg", width=180)
    st.markdown("---")
    st.markdown("### 🔧 Settings")
    model_choice = st.selectbox("Model", ["Default (Logistic Regression)", "Best Tuned Model"])
    st.markdown("---")
    st.markdown("### 📊 About")
    st.markdown("""
    This app analyzes the sentiment of Amazon product reviews using machine learning.
    
    **Sentiment Classes:**
    - 🟢 **Positive** — Score 4-5
    - 🟡 **Neutral** — Score 3
    - 🔴 **Negative** — Score 1-2
    """)
    st.markdown("---")
    st.markdown("Built with ❤️ using Streamlit")


# ── Header ───────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">📦 Amazon Review Sentiment Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Powered by Machine Learning — Analyze product review sentiments instantly</p>', unsafe_allow_html=True)

# Load model
try:
    if model_choice == "Best Tuned Model":
        base = os.path.join(os.path.dirname(__file__), "data", "processed")
        model, vectorizer = load_model(
            os.path.join(base, "best_tuned_model.pkl"),
            os.path.join(base, "best_tuned_vectorizer.pkl")
        )
    else:
        model, vectorizer = get_model()
    model_loaded = True
except FileNotFoundError as e:
    st.error(f"⚠️ Model not found: {e}")
    model_loaded = False

if model_loaded:
    # ── Tabs ─────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["✍️ Single Review", "📄 Batch Analysis", "📈 Dashboard"])

    # ── Tab 1: Single Review ─────────────────────────────────────────
    with tab1:
        st.markdown("### Analyze a Single Review")
        col1, col2 = st.columns([2, 1])

        with col1:
            review_text = st.text_area(
                "Enter your review text:",
                height=150,
                placeholder="e.g., This product is amazing! Great quality and fast shipping."
            )

            # Example reviews
            st.markdown("**Quick examples:**")
            ex_col1, ex_col2, ex_col3 = st.columns(3)
            with ex_col1:
                if st.button("😊 Positive Example"):
                    review_text = "Absolutely love this product! Best purchase I've made. The quality is outstanding and it arrived earlier than expected."
            with ex_col2:
                if st.button("😐 Neutral Example"):
                    review_text = "The product is okay. Nothing special but does what it says. Average quality for the price."
            with ex_col3:
                if st.button("😠 Negative Example"):
                    review_text = "Terrible product. Broke after one day. Waste of money, do not buy this. Customer service was unhelpful."

        with col2:
            if review_text and review_text.strip():
                result = predict_sentiment(review_text, model, vectorizer)
                sid = result['sentiment_id']
                emoji = ["😠", "😐", "😊"][sid]
                css_class = ["negative", "neutral", "positive"][sid]

                confidence = result.get('confidence')
                confidence_str = f"{confidence:.1f}%" if confidence is not None else "N/A"

                st.markdown(f"""
                <div class="sentiment-{css_class}">
                    <h2 style="margin:0">{emoji} {result['sentiment_label']}</h2>
                    <p style="margin:0.5rem 0 0 0">Confidence: <b>{confidence_str}</b></p>
                </div>
                """, unsafe_allow_html=True)

                if result.get('probabilities'):
                    st.markdown("#### Probability Breakdown")
                    for label, prob in result['probabilities'].items():
                        st.progress(prob / 100, text=f"{label}: {prob:.1f}%")

                st.markdown("#### Cleaned Text")
                st.code(result['cleaned_text'], language=None)
            else:
                st.info("👈 Enter a review to analyze")

    # ── Tab 2: Batch Analysis ────────────────────────────────────────
    with tab2:
        st.markdown("### Batch Analysis")
        st.markdown("Upload any CSV and choose whether to **predict sentiment** or **use existing labels**.")

        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df_upload = pd.read_csv(uploaded)
            st.success(f"File loaded: **{len(df_upload):,} rows**, **{len(df_upload.columns)} columns**")

            with st.expander("Preview uploaded data (first 5 rows)"):
                st.dataframe(df_upload.head(5), use_container_width=True)

            all_cols = list(df_upload.columns)

            # ── Text column selection ─────────────────────────────
            keywords = ['review_text', 'reviewtext', 'text', 'review', 'comment', 'body', 'description']
            default_text = all_cols[0]
            for kw in keywords:
                match = next((c for c in all_cols if kw in c.lower()), None)
                if match:
                    default_text = match
                    break

            text_col = st.selectbox("Select text column:", options=all_cols, index=all_cols.index(default_text))

            # ── Mode selector ─────────────────────────────────────
            # Detect existing sentiment column — exact match first, no 'category'
            sentiment_kws = ['sentiment', 'label']
            existing_sent_col = None
            # Priority: exact name match first
            for exact in ['sentiment', 'label', 'Sentiment', 'Label']:
                if exact in all_cols:
                    existing_sent_col = exact
                    break
            # Fallback: substring match (but NOT if it contains 'category' or 'product')
            if existing_sent_col is None:
                for c in all_cols:
                    cl = c.lower()
                    if any(kw in cl for kw in sentiment_kws) and 'category' not in cl and 'product' not in cl and c != text_col:
                        existing_sent_col = c
                        break

            mode_options = ["Predict with ML Model"]
            if existing_sent_col:
                mode_options.insert(0, f"Use Existing Labels")

            mode = st.radio("Analysis Mode:", mode_options)

            # Let user confirm / override the detected sentiment column
            if existing_sent_col and mode == "Use Existing Labels":
                existing_sent_col = st.selectbox(
                    "Select the column containing actual sentiment labels:",
                    options=all_cols,
                    index=all_cols.index(existing_sent_col)
                )

            if st.button("Run Analysis"):
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt

                clr_map = {'Positive': '#28a745', 'Neutral': '#ffc107', 'Negative': '#dc3545'}

                if mode.startswith("Use Existing"):
                    # ── Use existing sentiment column directly ────
                    df_upload['Display_Sentiment'] = df_upload[existing_sent_col].astype(str).str.strip().str.capitalize()
                    counts = df_upload['Display_Sentiment'].value_counts()

                    st.markdown("---")
                    st.markdown(f"#### Sentiment Distribution (from `{existing_sent_col}` column)")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total", f"{len(df_upload):,}")
                    c2.metric("Positive", f"{(df_upload['Display_Sentiment'] == 'Positive').sum():,}")
                    c3.metric("Neutral",  f"{(df_upload['Display_Sentiment'] == 'Neutral').sum():,}")
                    c4.metric("Negative", f"{(df_upload['Display_Sentiment'] == 'Negative').sum():,}")

                    fig, ax = plt.subplots(figsize=(5, 5))
                    ax.pie(counts.values, labels=counts.index,
                           colors=[clr_map.get(l, '#888') for l in counts.index],
                           autopct='%1.1f%%', startangle=140,
                           wedgeprops={'edgecolor': 'white', 'linewidth': 2})
                    ax.set_title(f"Sentiment Distribution\n(Source: {existing_sent_col})", fontsize=13)
                    st.pyplot(fig)
                    plt.close()

                else:
                    # ── Predict with ML model ─────────────────────
                    progress = st.progress(0, text="Predicting...")
                    results_list = []
                    total = len(df_upload)
                    for i, text in enumerate(df_upload[text_col].astype(str)):
                        r = predict_sentiment(text, model, vectorizer)
                        results_list.append(r)
                        if (i + 1) % max(1, total // 100) == 0:
                            progress.progress((i + 1) / total, text=f"Predicting {i+1}/{total}...")
                    progress.progress(1.0, text="Done!")

                    df_upload['Predicted_Sentiment'] = [r['sentiment_label'] for r in results_list]
                    conf_vals = [r.get('confidence') for r in results_list]
                    df_upload['Confidence_%'] = [f"{c:.1f}" if c is not None else "N/A" for c in conf_vals]
                    counts = df_upload['Predicted_Sentiment'].value_counts()

                    st.markdown("---")
                    st.markdown("#### ML Prediction Results")

                    # If actual labels exist, show ACTUAL counts in top stats bar
                    if existing_sent_col:
                        actual = df_upload[existing_sent_col].astype(str).str.strip().str.title()
                        predicted = df_upload['Predicted_Sentiment'].str.strip().str.title()

                        st.markdown("**Actual Labels (from CSV):**")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Total", f"{len(df_upload):,}")
                        c2.metric("Positive", f"{(actual == 'Positive').sum():,}")
                        c3.metric("Neutral",  f"{(actual == 'Neutral').sum():,}")
                        c4.metric("Negative", f"{(actual == 'Negative').sum():,}")

                        correct = (actual == predicted).sum()
                        accuracy = correct / len(df_upload) * 100
                        st.info(f"**Model Accuracy vs your labels:** {correct}/{len(df_upload)} correct = **{accuracy:.1f}%**")

                        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                        for ax, col, title in zip(axes,
                            [actual, predicted],
                            ["Actual Labels", "ML Predictions"]):
                            vc = col.value_counts()
                            ax.pie(vc.values, labels=vc.index,
                                   colors=[clr_map.get(l, '#888') for l in vc.index],
                                   autopct='%1.1f%%', startangle=140,
                                   wedgeprops={'edgecolor': 'white', 'linewidth': 2})
                            ax.set_title(title, fontsize=13)
                        st.pyplot(fig)
                        plt.close()
                    else:
                        fig, ax = plt.subplots(figsize=(5, 5))
                        ax.pie(counts.values, labels=counts.index,
                               colors=[clr_map.get(l, '#888') for l in counts.index],
                               autopct='%1.1f%%', startangle=140,
                               wedgeprops={'edgecolor': 'white', 'linewidth': 2})
                        ax.set_title("ML Predicted Sentiment Distribution", fontsize=13)
                        st.pyplot(fig)
                        plt.close()

                st.markdown("#### Full Results Table")
                st.dataframe(df_upload, use_container_width=True)
                csv_out = df_upload.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results as CSV", csv_out, "sentiment_results.csv", "text/csv")

    # ── Tab 3: Dashboard ─────────────────────────────────────────────
    with tab3:
        st.markdown("### 📈 Model Performance Dashboard")

        # Check for comparison results
        comp_path = os.path.join(os.path.dirname(__file__), "outputs", "model_comparison", "model_comparison.csv")
        tune_path = os.path.join(os.path.dirname(__file__), "outputs", "tuning", "tuning_results.csv")

        if os.path.exists(comp_path):
            st.markdown("#### Model Comparison Results")
            df_comp = pd.read_csv(comp_path)
            st.dataframe(df_comp, use_container_width=True)

            chart_path = os.path.join(os.path.dirname(__file__), "outputs", "model_comparison", "model_comparison.png")
            if os.path.exists(chart_path):
                st.image(chart_path, caption="Model Comparison", use_container_width=True)
        else:
            st.info("Run `python src/advanced_models.py` to generate model comparison results.")

        if os.path.exists(tune_path):
            st.markdown("#### Hyperparameter Tuning Results")
            df_tune = pd.read_csv(tune_path)
            st.dataframe(df_tune, use_container_width=True)

            tune_chart = os.path.join(os.path.dirname(__file__), "outputs", "tuning", "tuning_comparison.png")
            if os.path.exists(tune_chart):
                st.image(tune_chart, caption="Tuning Comparison", use_container_width=True)
        else:
            st.info("Run `python src/hyperparameter_tuning.py` to generate tuning results.")

        # EDA images
        eda_dir = os.path.join(os.path.dirname(__file__), "outputs", "eda")
        if os.path.exists(eda_dir):
            eda_files = sorted([f for f in os.listdir(eda_dir) if f.endswith('.png')])
            if eda_files:
                st.markdown("#### EDA Visualizations")
                for f in eda_files:
                    st.image(os.path.join(eda_dir, f), caption=f.replace('.png', '').replace('_', ' ').title(),
                             use_container_width=True)
