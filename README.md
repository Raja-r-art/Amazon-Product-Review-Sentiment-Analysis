# 📦 Amazon Product Review Sentiment Analysis

A comprehensive **NLP & Machine Learning** project that analyzes Amazon product review sentiments using multiple ML models, with an interactive Streamlit web app for real-time predictions.

---

## 🚀 Features

| Feature | Description |
|---|---|
| **Data Preprocessing** | Text cleaning, lemmatization, stopword removal, sentiment labeling |
| **EDA & Visualization** | Word clouds, rating distributions, n-gram analysis, time series, correlation heatmaps |
| **Multi-Model Training** | Logistic Regression, Random Forest, LinearSVC, Gradient Boosting, Naive Bayes |
| **Hyperparameter Tuning** | GridSearchCV with cross-validation for optimal model selection |
| **Prediction Engine** | Single & batch sentiment prediction with confidence scores |
| **Streamlit Web App** | Interactive UI for real-time analysis, batch CSV upload, and model dashboard |

---

## 📁 Project Structure

```
Amazon-Product-Review-Analysis/
├── data/
│   ├── raw/
│   │   └── Reviews.csv                  # Raw Amazon reviews dataset
│   └── processed/
│       ├── cleaned_reviews.csv           # Preprocessed reviews
│       ├── sentiment_model.pkl           # Trained LR model
│       ├── tfidf_vectorizer.pkl          # Fitted TF-IDF vectorizer
│       ├── best_model.pkl                # Best model from comparison
│       ├── best_tuned_model.pkl          # Best hyperparameter-tuned model
│       └── best_tuned_vectorizer.pkl     # Vectorizer for tuned model
├── src/
│   ├── preprocess.py                     # Data cleaning pipeline
│   ├── train_model.py                    # Basic model training
│   ├── eda.py                            # Exploratory Data Analysis
│   ├── predict.py                        # Prediction / Inference
│   ├── advanced_models.py                # Multi-model comparison
│   └── hyperparameter_tuning.py          # GridSearchCV tuning
├── outputs/
│   ├── eda/                              # EDA visualization plots
│   ├── model_comparison/                 # Model comparison charts
│   └── tuning/                           # Tuning results
├── app.py                                # Streamlit web application
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Amazon-Product-Review-Analysis.git
cd Amazon-Product-Review-Analysis
```

### 2. Create Virtual Environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

---

## 🏃 Usage

### Step 1: Preprocess Data
```bash
cd src
python preprocess.py
```
Cleans raw reviews and saves `cleaned_reviews.csv`.

### Step 2: Run EDA
```bash
python eda.py
```
Generates 8 visualization plots in `outputs/eda/`.

### Step 3: Train Basic Model
```bash
python train_model.py
```
Trains a Logistic Regression model and saves it.

### Step 4: Compare Advanced Models
```bash
python advanced_models.py
```
Trains 5 models and generates comparison charts in `outputs/model_comparison/`.

### Step 5: Hyperparameter Tuning
```bash
python hyperparameter_tuning.py
```
Runs GridSearchCV and saves the best tuned model.

### Step 6: Run Predictions (CLI)
```bash
python predict.py
```
Interactive CLI to test predictions on custom text.

### Step 7: Launch Web App
```bash
cd ..
streamlit run app.py
```
Opens the Streamlit dashboard at `http://localhost:8501`.

---

## 🤖 Models & Performance

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | Baseline | Baseline |
| Random Forest | Compared | Compared |
| LinearSVC | Compared | Compared |
| Gradient Boosting | Compared | Compared |
| Multinomial NB | Compared | Compared |

> Run `advanced_models.py` to populate actual scores.

---

## 📊 Sentiment Classes

| Score | Sentiment | Label |
|---|---|---|
| 1–2 | Negative 😠 | 0 |
| 3 | Neutral 😐 | 1 |
| 4–5 | Positive 😊 | 2 |

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **scikit-learn** — ML models & pipelines
- **NLTK** — Text preprocessing
- **Pandas / NumPy** — Data manipulation
- **Matplotlib / Seaborn / WordCloud** — Visualization
- **Streamlit** — Web application

---

## 📝 Dataset

The dataset used is the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) from Kaggle, containing ~568K food reviews with ratings, review text, and metadata.

---

## 📜 License

This project is for educational purposes. The dataset is subject to its own licensing terms on Kaggle.
