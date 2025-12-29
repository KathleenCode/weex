import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import time
import ccxt  # <-- TEMPORARY: Using ccxt (Binance proxy) for data until WEEX approval
# import weex  # <-- UNCOMMENT THIS LATER: Official WEEX Python SDK (after approval)

# ------------------- CONFIG (Easy for beginners to tweak) -------------------
SYMBOL = 'BTC/USDT'          # Allowed pairs: BTC/USDT, ETH/USDT, SOL/USDT, etc.
TIMEFRAME = '1h'             # 1-hour candles
LEVERAGE_MAX = 20            # Hackathon rule: never exceed 20x
BASE_POSITION_USDT = 100     # Base trade size in USDT (will be reduced by risk)
VOL_SPIKE_FACTOR = 2.0       # Counterfactual: simulate 2x volatility
MIN_TRADE_SIZE = 10          # Ensure we trade enough to hit min 10 trades rule

# ------------------- YOUR WEEX API KEYS (ADD AFTER APPROVAL) -------------------
# WEEX_API_KEY = 'your_api_key_here'
# WEEX_SECRET = 'your_secret_here'
# WEEX_PASSPHRASE = 'your_passphrase_if_needed'  # Some exchanges require this

# ------------------- Step 1: Initialize Exchange Client -------------------
# TEMPORARY: Using ccxt to fetch public data (no keys needed)
exchange = ccxt.binance({
    'options': {'defaultType': 'future'}
})

# LATER: Replace the above with official WEEX client after approval
# Uncomment this block when you have API access:
"""
from weex import WeexClient  # Official SDK from https://www.weex.com/api-doc/ai/intro

client = WeexClient(
    api_key=WEEX_API_KEY,
    secret=WEEX_SECRET,
    passphrase=WEEX_PASSPHRASE,  # if required
    testnet=False  # Competition uses real/test funds provided by WEEX
)

# Set leverage once at start (example for BTC)
client.set_leverage(symbol=SYMBOL, leverage=10)  # Will be dynamic per trade
"""

# ------------------- Step 2: Fetch Historical Data -------------------
def fetch_data():
    # TEMPORARY: Fetch from Binance (very similar prices to WEEX)
    ohlcv = exchange.fetch_ohlcv(SYMBOL.replace('/', ''), TIMEFRAME, limit=1000)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

# LATER: Replace fetch_data() with WEEX private endpoint if needed
# Example: df = client.get_kline(symbol=SYMBOL, interval='1h', limit=1000)

# ------------------- Step 3: Add Features -------------------
def add_features(df):
    df['returns'] = df['close'].pct_change()
    df['rsi'] = 100 - (100 / (1 + (df['close'].diff(1).clip(lower=0).rolling(14).mean() /
                                 abs(df['close'].diff(1)).clip(upper=0).rolling(14).mean())))
    df['volatility'] = df['returns'].rolling(20).std()
    df['volume_change'] = df['volume'].pct_change()
    df = df.dropna()
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)  # Next hour up = 1
    return df

# ------------------- Step 4: Train Model -------------------
def train_model(df):
    features = ['returns', 'rsi', 'volatility', 'volume_change', 'open', 'high', 'low', 'close', 'volume']
    X = df[features]
    y = df['target']
    train_data = lgb.Dataset(X[:-100], y[:-100])
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.9
    }
    model = lgb.train(params, train_data, num_boost_round=200)
    return model, features

# ------------------- Step 5: Explainability & Graphs -------------------
def explain_and_plot(model, features, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    shap.summary_plot(shap_values, X, show=False)
    plt.savefig('shap_summary.png')
    plt.close()

    shap.force_plot(explainer.expected_value, shap_values[-1:], X.iloc[-1:], matplotlib=True, show=False)
    plt.savefig('shap_force_latest.png')
    plt.close()

    print("Graphs saved: shap_summary.png and shap_force_latest.png → Add to GitHub!")

# ------------------- Step 6: Counterfactual Risk + Signal -------------------
def get_signal_and_risk(model, explainer, current_data):
    pred = model.predict(current_data)[0]
    shap_vals = explainer.shap_values(current_data)[0]

    # Counterfactual: What if volatility doubles?
    cf_data = current_data.copy()
    cf_data['volatility'] *= VOL_SPIKE_FACTOR
    cf_pred = model.predict(cf_data)[0]

    # Risk reduction factor (0 = no reduction, higher = more cautious)
    risk_reduction = max(0, (pred - cf_pred) / pred if pred > 0 else 0)
    position_size = BASE_POSITION_USDT * (1 - risk_reduction)

    if position_size < MIN_TRADE_SIZE:
        return None, 0, position_size

    # Dynamic leverage based on confidence (but never over 20x)
    confidence = max(pred, 1 - pred)
    leverage = min(LEVERAGE_MAX, 5 + 15 * confidence)  # 5x to 20x

    if pred > 0.55:
        return 'LONG', leverage, position_size
    elif pred < 0.45:
        return 'SHORT', leverage, position_size
    return None, 0, position_size

# ------------------- ORDER PLACEMENT CODE (COMMENTED OUT FOR SAFETY) -------------------
def place_order(side, size, leverage, symbol=SYMBOL):
    """
    This is where real orders will be placed during the live competition.
    Currently commented out — safe to test without trading.
    """
    print(f"PLACING ORDER: {side} {size:.2f} USDT worth of {symbol} at {leverage}x leverage")

    # UNCOMMENT THIS BLOCK DURING LIVE COMPETITION (after WEEX approval)
    """
    try:
        # Set leverage for this symbol (if not already set)
        client.set_leverage(symbol=symbol, leverage=int(leverage))

        # Place market order (fast execution)
        order = client.create_order(
            symbol=symbol,
            type='market',
            side='buy' if side == 'LONG' else 'sell',
            amount=size,  # Size in USDT (WEEX may require contract qty — adjust if needed)
            params={'positionSide': side}  # For hedge mode if enabled
        )
        print(f"Order placed successfully: {order}")
        return order
    except Exception as e:
        print(f"Order failed: {e}")
    """

# ------------------- Main Training & Live Loop -------------------
if __name__ == '__main__':
    print("Training model on historical data...")
    df = fetch_data()
    df = add_features(df)
    model, features = train_model(df)
    X = df[features]
    explainer = shap.TreeExplainer(model)
    explain_and_plot(model, features, X[-100:])

    print("\nBot is ready! Live trading loop starts below.")
    print("During competition: Run this 24/7 on your PC or cloud server.\n")

    while False:  # CHANGE TO: while True  during live phase
        try:
            current_df = fetch_data().iloc[-1:]
            current_features = add_features(current_df)[features].iloc[-1:].copy()

            signal, leverage, size = get_signal_and_risk(model, explainer, current_features)

            if signal:
                print(f"\nSignal: {signal} | Confidence-based leverage: {leverage}x | Risk-adjusted size: ${size:.2f}")
                place_order(signal, size, leverage)  # Currently prints only (safe)
            else:
                print("No strong signal — holding position.")

            time.sleep(3600)  # Wait 1 hour (matches 1h timeframe)

        except Exception as e:
            print(f"Error in loop: {e}")
            time.sleep(60)