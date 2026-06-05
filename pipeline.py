# pipeline.py
# End-to-end pipeline: Fetch data → Sentiment → Features → Train → Evaluate
# Run this file to train the complete model for a ticker.

import os
import json
import argparse
import pandas as pd
from pathlib import Path

from config import DEFAULT_TICKER, TICKERS, TRAIN_TEST_SPLIT
from data.fetcher import load_or_fetch_data
from models.sentiment import get_sentiment_analyzer
from models.features import build_feature_matrix
from models.predictor import StockPredictor, run_prophet_baseline


def run_pipeline(ticker: str,
                 use_finbert: bool = True,
                 force_refresh: bool = False,
                 forecast_horizon: int = 1) -> dict:
    """
    Complete end-to-end pipeline for one ticker.

    Steps:
    1. Fetch/load stock price data and news headlines
    2. Run sentiment analysis (FinBERT or rule-based)
    3. Engineer features (technical indicators + sentiment)
    4. Train baseline (Prophet) + hybrid (XGBoost) models
    5. Evaluate and compare models
    6. Generate charts (predictions + SHAP)

    Args:
        ticker: Stock ticker symbol (e.g. 'AAPL')
        use_finbert: If True, use FinBERT (slower, better). False = fast rule-based.
        force_refresh: Re-download data even if cached
        forecast_horizon: Days ahead to predict

    Returns:
        Dict with all evaluation metrics
    """
    print(f"\n{'='*60}")
    print(f"  STOCK SENTIMENT PIPELINE: {ticker}")
    print(f"  FinBERT: {use_finbert} | Horizon: {forecast_horizon}d | Refresh: {force_refresh}")
    print(f"{'='*60}\n")

    # ─── Step 1: Data Collection ──────────────────────────────────
    print("STEP 1: Data Collection")
    print("-" * 40)
    price_df, news_df = load_or_fetch_data(ticker, force_refresh=force_refresh)
    print(f"  ✓ Price data: {len(price_df)} days ({price_df.index[0].date()} → {price_df.index[-1].date()})")
    print(f"  ✓ News data: {len(news_df)} articles")

    # ─── Step 2: Sentiment Analysis ───────────────────────────────
    print("\nSTEP 2: Sentiment Analysis")
    print("-" * 40)
    analyzer = get_sentiment_analyzer(use_finbert=use_finbert)

    if use_finbert:
        print("  Using FinBERT (finance-tuned BERT) — first run downloads model...")
    else:
        print("  Using rule-based sentiment (fast, lower accuracy)")

    news_with_sentiment = analyzer.analyze_news_df(news_df)
    daily_sentiment = analyzer.aggregate_daily_sentiment(news_with_sentiment)
    print(f"  ✓ Sentiment computed for {len(daily_sentiment)} days")

    if len(daily_sentiment) > 0:
        avg_score = daily_sentiment["sentiment_mean"].mean()
        print(f"  ✓ Average sentiment score: {avg_score:+.4f} "
              f"({'positive' if avg_score > 0 else 'negative' if avg_score < 0 else 'neutral'})")

    # Save sentiment results
    sentiment_path = f"data/processed/{ticker}_sentiment.csv"
    os.makedirs("data/processed", exist_ok=True)
    news_with_sentiment.to_csv(f"data/processed/{ticker}_news_sentiment.csv", index=False)
    daily_sentiment.to_csv(sentiment_path, index=False)
    print(f"  ✓ Saved sentiment → {sentiment_path}")

    # ─── Step 3: Feature Engineering ──────────────────────────────
    print("\nSTEP 3: Feature Engineering")
    print("-" * 40)
    feature_df = build_feature_matrix(
        price_df, daily_sentiment,
        forecast_horizon=forecast_horizon
    )

    # ─── Step 4: Baseline Model ────────────────────────────────────
    print("\nSTEP 4: Baseline Model (Prophet — Price Only)")
    print("-" * 40)
    baseline_metrics, baseline_preds = run_prophet_baseline(price_df, TRAIN_TEST_SPLIT)

    # ─── Step 5: Train Hybrid Model ────────────────────────────────
    print("\nSTEP 5: Hybrid Model (XGBoost + Sentiment)")
    print("-" * 40)
    predictor = StockPredictor(ticker)
    results = predictor.train(feature_df)

    # ─── Step 6: Charts ────────────────────────────────────────────
    print("\nSTEP 6: Generating Charts")
    print("-" * 40)
    try:
        pred_chart = predictor.plot_predictions()
        print(f"  ✓ Predictions chart → {pred_chart}")
    except Exception as e:
        print(f"  ⚠ Prediction chart failed: {e}")

    try:
        shap_chart = predictor.plot_shap(feature_df)
        print(f"  ✓ SHAP chart → {shap_chart}")
    except Exception as e:
        print(f"  ⚠ SHAP chart failed: {e}")

    # ─── Final Summary ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS: {ticker}")
    print(f"{'='*60}")

    if baseline_metrics:
        print(f"  Prophet Baseline   RMSE: {baseline_metrics['rmse']:.4f}")

    print(f"  XGBoost Price-Only RMSE: {results['price_only']['rmse']:.4f}")
    print(f"  XGBoost Hybrid     RMSE: {results['hybrid']['rmse']:.4f}")
    print(f"  Sentiment Boost:        {results['improvement_pct']:+.2f}%")
    print(f"  Directional Accuracy:   {results['hybrid']['directional_accuracy']:.1f}%")
    print(f"{'='*60}\n")

    return results


def run_all_tickers(use_finbert: bool = True):
    """Run pipeline for all configured tickers."""
    all_results = {}
    for ticker in TICKERS:
        try:
            results = run_pipeline(ticker, use_finbert=use_finbert)
            all_results[ticker] = results
        except Exception as e:
            print(f"[Error] Pipeline failed for {ticker}: {e}")
            import traceback
            traceback.print_exc()

    # Save combined results
    combined_path = "results/all_tickers_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Pipeline] All results saved → {combined_path}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Sentiment Prediction Pipeline")
    parser.add_argument("--ticker", type=str, default=DEFAULT_TICKER,
                        help="Stock ticker (default: AAPL)")
    parser.add_argument("--all", action="store_true",
                        help="Run for all configured tickers")
    parser.add_argument("--no-finbert", action="store_true",
                        help="Use fast rule-based sentiment (no FinBERT)")
    parser.add_argument("--refresh", action="store_true",
                        help="Force re-download all data")
    parser.add_argument("--horizon", type=int, default=1,
                        help="Forecast horizon in days (default: 1)")

    args = parser.parse_args()

    if args.all:
        run_all_tickers(use_finbert=not args.no_finbert)
    else:
        run_pipeline(
            ticker=args.ticker,
            use_finbert=not args.no_finbert,
            force_refresh=args.refresh,
            forecast_horizon=args.horizon
        )
