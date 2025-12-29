# WEEX AI Wars: Alpha Awakens

**Project:** Explainable AI Trading Bot with Counterfactual Risk Management


## Overview
A simple, transparent, and beginner-friendly AI trading bot for the WEEX AI Hackathon.

- **Core Model**: LightGBM classifier predicts short-term price direction (up/down) on 1-hour timeframe.
- **Explainability**: SHAP values show exactly why each trading decision is made.
- **Risk Management**: Counterfactual analysis ("What if volatility doubles?") dynamically reduces position size and leverage (never exceeds 20x).
- **Live Trading Ready**: Fully automated, meets minimum 10-trade requirement, uses safe market orders.

**Allowed Pairs Tested**: BTC/USDT (easily changeable to ETH, SOL, ADA, LTC, DOGE, XRP, BNB)

## Key Features
- Deep AI integration with clear, human-readable explanations
- Strong emphasis on risk control and transparency
- Generates visual explanations automatically
- Minimal code (~250 lines) — easy to understand and modify

## Visuals

![SHAP Summary Plot](shap_summary.png)  
*Global feature importance – shows which indicators drive predictions*

![SHAP Force Plot - Latest Prediction](shap_force_latest.png)  
*Detailed explanation of the most recent trading signal*

## How It Works
1. Fetches historical and real-time data
2. Engineers simple features (RSI, returns, volatility, volume)
3. Trains LightGBM binary classifier
4. Uses SHAP for explainability
5. Applies counterfactual simulation to adjust position size
6. Places market orders only when confidence is high and risk is acceptable

## Setup & Running
```bash
pip install lightgbm shap pandas numpy matplotlib ccxt
python weex_ai_bot.py
```

 🚀

*Built for WEEX AI Wars: Alpha Awakens – December 2025*