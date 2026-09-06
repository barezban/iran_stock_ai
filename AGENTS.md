# AGENTS.md

## Repository expectations

-Project Name: 
	Project’s name abbreviation: Iran_Stock_AI

-Project Description:
   There are more than 600 different stocks from different sectors and industries with different starting date Within the Iran stock market. Some stocks have been on the market for more than ten years, while others have entered the stock market in the last year. The daily price history of each stock, including columns of: J-Date (Jalali Date), Weekday, Value, Volume, Open, High, Low, Close, and Final are stored in *.csv files which * is the name of stock's symbol. The index of these *.csv files is Date (In Gregorian)
I would like to develop an AI based platform to analyze all +600 stocks in the Iranian stock market daily and find the best stocks to buy. My objective is to identify low-risk, high-reward entry points for medium- and long-term investment in the Iranian stock market. My desired horizon to trade is the 5 or 10  future candles.

-Goal: Developing a production quantitative trading platform.


-Algorithm:

   I would actually formulate the problem as a two-stage system:
Stage A: Market forecasting
Stage B: Market stocks ranking

Stage A: Market forecasting 
1) Quantile Regressors
The trader should run some XGBoost/LightGBM/Catboost or other quantile regressors on the stock prices to estimate the Q10, Q50, and Q90 quantiles for the following targets:
	1- Maximum Return (MR) within the future candles.
	2- Maximum Drawdown (DD) before the MR.
	3- Time to reach the Peak (TP).
2) Classic Classification:
He should run two classic classification models to predict the following probabilities::
	4- Probability of achieving at least a 10% return within 5 candles .
	5- Probability of drop to at most 5% Drawdown within the future 5 candles.

The probabilities of two classification models should be calibrated using Isotonic Regression.

Number of models in the stage A: 3 quantile models + 2 classifiers = 5 models per (horizon * fold)

A relevance score is computed based on the above computed targets to rank stocks. for each stock on each day, predict:
	Q10: pessimistic outcome.
	Q50: expected (median) outcome.
	Q90: optimistic outcome.

Then derive additional features:
	Expected return = Q50.
	Upside potential = Q90 − Q50.
	Downside risk = Q50 − Q10.
	Uncertainty = Q90 − Q10.
	Skewness proxy = (Q90 − Q50) − (Q50 − Q10).

Finally, instead of ranking by the median alone, rank using a score such as
	Score = Q50 / (Q90 − Q10 + ε)

Evaluation: Evaluate using regression metrics:
   MAE
   RMSE
   Pinball Loss
   Coverage Probability
   Interval Width
   Calibration Error

Stage B: Rank Model
The trader should run an XGBoost rank (rank:ndcg) model to rank stocks based on the relevance score and determine the top k stocks.

Number of models in stage B: 1 rank model per (horizon * fold)

In ranking model instead of using one ranking label, compute:
	Relevance_Score = f( MaxReturn, Drawdown, TimeToPeak)

For example: 
	Relevance_Score = MaxReturn^(1.5) * exp(−0.05 *  TimeToPeak)  / (1 + MaxDrawdown) 

The trader would rank all stocks using the XGBoost rank (rank:ndcg) model, select k top stocks, and analyze the results of the quantile regressors and two classifiers for these k top stocks to determine the best M stocks to buy.

Evaluation: Ranking metrics:
	NDCG@10
	MAP@10
	Precision@10
	Spearman
	Top-10 Return
	Top-10 Sharpe
	Top-10 Drawdown
	Information Ratio

Hint: Weight recent observations more heavily:
	The Iranian market changes over time. A pattern from 2015 may not be as relevant today. You should assign a sample weight such as: wi = exp(−λ × Age) and pass it to sample_weight during training.

- Road Map for development of the production quantitative trading platform:
	The overall road map for development of the present production quantitative trading platform is as following:

	1. data ingestion and validation,
	2. feature engineering,
	3. target generation,
	4. walk-forward validation,
	5. quantile model training,
	6. classification model training,
	7. ranking model training,
	8. model persistence,
	9. evaluation,
	10. daily inference,
	11. and portfolio selection.

I would like to implement the present project incrementally in  the production quality. A practical development order would be:

	1- Project structure and configuration.
	2- Data loading and preprocessing.
	3- Complete feature engineering library.
	4- Target generation.
	5- Walk-forward dataset builder.
	6- Stage A.1 quantile training pipeline.
	7- Stage A.2 classifier training pipeline.
	8- Stage B ranking pipeline.
	10- Evaluation and backtesting framework.
	11- Daily inference and decision engine.

The details of implementation order should be as following: 

1. Project architecture
	-Directory structure
	-Configuration system
	-Logging
	-Constants
	-Data model
2. Data engine
	-Read all 600 CSV files
	-Data validation
	-Missing-value handling
	-Corporate action handling
	-Trading calendar alignment
3. Feature engine
	-Price action
	-Candlestick patterns
	-Trend
	-Ichimoku
	-Momentum
	-Volatility
	-Volume
	-Support/resistance
	-Market regime
	-Market context
	-Cross-sectional features
4. Target engine
	-Maximum return
	-Maximum drawdown before peak
	-Time to peak
	-Relevance score
	-Quantile targets
	-Probability (Return > 10%)
	-Probability (Drawdown < 5%)
5. Dataset builder
	-Walk-forward splits
	-Expanding-window validation
	-Group generation for ranking
	-Leakage prevention
6. Stage A models
	-XGBoost quantile models
	-Classifiers
	-Hyperparameter optimization
	-Calibration
	-Out-of-fold prediction generation
7. Stage B model
	-XGBoost rank:ndcg
	-Daily grouping
	-Ranking metrics
	-Cross-validation
8. Evaluation framework
	-Pinball loss
	-Coverage
	-NDCG
	-Precision@K
	-Top-K portfolio simulation
	-Feature importance
	-SHAP analysis
9. Decision engine
	-Daily prediction
	-Ranking
	-Risk filtering
	-Portfolio construction
	-Final buy list
10. Deployment
	-Saved models
	-Incremental retraining
	-Daily execution script
	-Configuration files

- System Architecture:

     You should implement a three-layered architecture as follow:

Layer 1
Forecasting
↓
Quantile Models
↓
Classifiers
↓
Layer 2
Ranking
↓
rank:ndcg
↓
Layer 3
Portfolio Optimization

	You should use the following high-level architecture:

iran_stock_ai/
│
├── config/
├── data/
├── features/
├── targets/
├── models/
├── ranking/
├── evaluation/
├── backtest/
├── inference/
├── portfolio/
├── utils/
├── tests/
├── notebooks/
├── scripts/
│
├── train_stage_a.py
├── train_stage_b.py
├── predict_today.py
├── backtest.py
│
└── requirements.txt

	The Production Standards that should be satisfied:
The end result should be a maintainable, extensible codebase suitable for daily operation and future research, so you should follow the below standards:
	-Object-oriented architecture
	-Type hints throughout
	-Complete documentation
	-Unit tests
	-Configuration-driven parameters
	-Cache-Centered modules
	-Modular feature pipeline
	-Parallel processing for 600 stocks
	-Optimized memory usage
	-Reproducible training
	-Professional logging and error handling


-Complete Directory Structure :

   The complete directory structure must be as follows:

iran_stock_ai/
│
├── config/
│   ├── __init__.py
│   ├── settings.py
│   ├── paths.py
│   ├── constants.py
│   └── logging_config.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   ├── targets/
│   ├── models/
│   ├── predictions/
│   └── cache/
│
├── src/
│   ├── core/
│   │
│   ├── loaders/
│   │
│   ├── preprocessing/
│   │
│   ├── features/
│   │
│   ├── targets/
│   │
│   ├── validation/
│   │
│   ├── models/
│   │
│   ├── ranking/
│   │
│   ├── evaluation/
│   │
│   ├── inference/
│   │
│   ├── portfolio/
│   │
│   ├── visualization/
│   │
│   └── utils/
│
├── tests/
│
├── notebooks/
│
├── scripts/
│
└── logs/




