# 📈 AI Stock Sentiment + Price Prediction System
**B.Tech AIML Final Year Project**

A hybrid AI system that combines **FinBERT NLP sentiment analysis** from financial news with **machine learning price forecasting** to predict stock price movements.

---

## 🏗️ Project Structure
```
stock_sentiment/
├── data/
│   └── fetcher.py          # Stock price + news data collection
├── models/
│   ├── sentiment.py        # FinBERT sentiment analysis
│   ├── features.py         # Feature engineering
│   └── predictor.py        # XGBoost + LSTM prediction models
├── utils/
│   └── indicators.py       # Technical indicators (RSI, MACD, etc.)
├── dashboard/
│   └── app.py              # Streamlit interactive dashboard
├── pipeline.py             # End-to-end pipeline runner
├── config.py               # All configuration settings
├── requirements.txt        # Python dependencies
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get FREE API Keys
| API | URL | Free Tier |
|-----|-----|-----------|
| NewsAPI | https://newsapi.org/register | 100 requests/day |
| Reddit (PRAW) | https://www.reddit.com/prefs/apps | Free |

### 3. Add API Keys to `config.py`
```python
NEWS_API_KEY = "your_newsapi_key_here"
REDDIT_CLIENT_ID = "your_reddit_client_id"
REDDIT_CLIENT_SECRET = "your_reddit_secret"
```

### 4. Run the Full Pipeline
```bash
python pipeline.py
```

### 5. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 🔬 Methodology

```
News Headlines + Reddit Posts
        ↓
    FinBERT NLP
  (Sentiment Score)
        ↓
Feature Engineering ← Stock Price (yFinance)
  (RSI, MACD, Lag)      (OHLCV Data)
        ↓
   XGBoost Model
   (Hybrid Prediction)
        ↓
   Dashboard + SHAP
  (Explainability)
```

---

## 📊 Key Results Format
Your report should show:
- **Baseline RMSE** (price only, no sentiment)
- **Hybrid RMSE** (price + sentiment)
- **% Improvement** = (Baseline - Hybrid) / Baseline × 100
- **SHAP Feature Importance** chart

---

## 🛠️ Tech Stack
- **Data**: yFinance, NewsAPI, PRAW
- **NLP**: HuggingFace Transformers, FinBERT
- **ML**: XGBoost, Scikit-learn, Prophet
- **Explainability**: SHAP
- **Visualization**: Plotly, Streamlit
- **Storage**: Pandas, SQLite

---

## 📝 For Report
- Model: ProsusAI/finbert (Araci, 2019)
- Dataset: Real-time stock + news data
- Evaluation: MAE, RMSE, Directional Accuracy
- Future Scope: Real-time trading signals, portfolio optimization
