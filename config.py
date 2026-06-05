# config.py — Central configuration for the entire project

# =====================================================================
# API KEYS — Replace with your actual keys
# =====================================================================
NEWS_API_KEY = "your_newsapi_key_here"          # https://newsapi.org/register
REDDIT_CLIENT_ID = "your_reddit_client_id"      # https://www.reddit.com/prefs/apps
REDDIT_CLIENT_SECRET = "your_reddit_secret"
REDDIT_USER_AGENT = "StockSentimentBot/1.0"

# =====================================================================
# Stock Configuration
# =====================================================================
TICKERS = ["AAPL", "TSLA", "GOOGL", "MSFT", "AMZN"]  # Add/remove tickers
DEFAULT_TICKER = "AAPL"
LOOKBACK_DAYS = 365        # How many days of historical data to fetch
FORECAST_DAYS = 7          # How many days ahead to predict
TRAIN_TEST_SPLIT = 0.8     # 80% train, 20% test

# =====================================================================
# Sentiment Model
# =====================================================================
SENTIMENT_MODEL = "ProsusAI/finbert"   # FinBERT model from HuggingFace
SENTIMENT_BATCH_SIZE = 16              # Reduce to 8 if running on low RAM
MAX_HEADLINE_LENGTH = 512              # Max tokens per headline

# =====================================================================
# Feature Engineering
# =====================================================================
LAG_DAYS = [1, 2, 3, 5, 7]           # Lag features for price and sentiment
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BOLLINGER_PERIOD = 20

# =====================================================================
# Model Parameters
# =====================================================================
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42
}

LSTM_PARAMS = {
    "sequence_length": 30,   # Days to look back
    "lstm_units": 64,
    "dropout": 0.2,
    "epochs": 50,
    "batch_size": 32
}

# =====================================================================
# File Paths
# =====================================================================
DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODEL_DIR = "models/saved"
RESULTS_DIR = "results"

# =====================================================================
# Dashboard
# =====================================================================
DASHBOARD_TITLE = "Stock Sentiment Intelligence Dashboard"
CHART_THEME = "plotly_dark"
