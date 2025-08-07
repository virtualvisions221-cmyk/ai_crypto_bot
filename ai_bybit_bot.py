import ccxt
import pandas as pd
import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
import requests
import logging

# === KONFIGURACJA ===
TELEGRAM_BOT_TOKEN = "8477709111:AAFOkcyGSw_oKmgD6ShuBZYKG92ryadl_iI"
TELEGRAM_CHAT_ID = "-1002769186812"
SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
TIMEFRAME = "5m"
CHECK_INTERVAL = 60  # co ile sekund bot działa

exchange = ccxt.bybit({
    'apiKey': 'fuZqZ8RCUh9byXQFCW',
    'secret': 'KvTLGz1fpSG4wHQ1oyvFYifuelqDdqprsfo7',
    'enableRateLimit': True,
    'options': {
        'defaultType': 'spot',
    },
})

# === WYSYŁANIE WIADOMOŚCI DO TELEGRAMA ===
def send_telegram_message(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown"
    }
    try:
        response = requests.post(url, data=payload)
        if response.status_code != 200:
            logging.error(f"Błąd Telegrama: {response.text}")
    except Exception as e:
        logging.error(f"Wyjątek przy wysyłaniu wiadomości: {e}")

# === RSI ===
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# === PASEK CONFIDENCE ===
def confidence_bar(confidence):
    filled = int(confidence // 20)
    empty = 5 - filled
    return '🟩' * filled + '⬜' * empty

# === PRZYGOTOWANIE DANYCH ===
def prepare_features(df):
    df['return'] = df['close'].pct_change()
    df['volatility'] = df['return'].rolling(5).std()
    df['sma'] = df['close'].rolling(5).mean()
    df['sma20'] = df['close'].rolling(20).mean()
    df['rsi'] = compute_rsi(df['close'])
    df = df.dropna()
    X = df[['return', 'volatility', 'sma']]
    y = np.where(df['close'].shift(-1) > df['close'], 1, 0)  # 1 = BUY, 0 = SELL
    return df, X, y

# === TRENING MODELU ===
def train_model(df):
    _, X, y = prepare_features(df)
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    return model

# === PREDYKCJA Z CONFIDENCE ===
def predict_signal(model, df):
    df, X, _ = prepare_features(df)
    if X.empty:
        return "HOLD", 0.0, df
    proba = model.predict_proba(X.tail(1))[0]
    pred = model.predict(X.tail(1))[0]
    confidence = round(proba[pred] * 100, 2)
    signal = "BUY" if pred == 1 else "SELL"
    return signal, confidence, df

# === POBIERANIE DANYCH ===
def fetch_ohlcv(symbol):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=100)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    return df

# === GŁÓWNA PĘTLA ===
def main():
    logging.basicConfig(level=logging.INFO)
    models = {}
    last_signals = {}

    send_telegram_message("🤖 *Bot AI uruchomiony i gotowy!*")

    while True:
        for symbol in SYMBOLS:
            try:
                df = fetch_ohlcv(symbol)
                if df.empty:
                    continue

                if symbol not in models:
                    models[symbol] = train_model(df)
                    logging.info(f"🔧 Model wytrenowany dla {symbol}")

                signal, confidence, df = predict_signal(models[symbol], df)

                if last_signals.get(symbol) != signal:
                    last_signals[symbol] = signal

                    # Dane dodatkowe
                    price = df['close'].iloc[-1]
                    timestamp = pd.to_datetime(df['timestamp'].iloc[-1], unit='ms')
                    change_1h = ((df['close'].iloc[-1] - df['close'].iloc[-12]) / df['close'].iloc[-12]) * 100
                    volume = df['volume'].iloc[-1]
                    trend = "⬆️ UP" if df['sma'].iloc[-1] > df['sma20'].iloc[-1] else "⬇️ DOWN"
                    rsi = df['rsi'].iloc[-1]
                    if rsi > 70:
                        rsi_state = "Overbought"
                    elif rsi < 30:
                        rsi_state = "Oversold"
                    else:
                        rsi_state = "Neutral"

                    emoji = {
                        "BUY": "🟢",
                        "SELL": "🔴",
                        "HOLD": "🟡"
                    }.get(signal, "❔")

                    message = (
                        f"📢 *AI Trading Signal*\n"
                        f"*Pair:* `{symbol}`\n"
                        f"*Timeframe:* `{TIMEFRAME}`\n"
                        f"*Signal:* {emoji} *{signal}*\n"
                        f"*Price:* `{price:.2f} USDT`\n"
                        f"*Resistance:* `{df['high'].rolling(10).max().iloc[-1]:.0f}` \n"
                        f"*Support:* `{df['low'].rolling(10).min().iloc[-1]:.0f}` \n"
                        f"*1h Change:* `{change_1h:.2f}%`\n"
                        f"*Volume:* `{volume:.2f}`\n"
                        f"*RSI:* `{rsi:.2f}` ({rsi_state}) ⚠️\n"
                        f"*Trend:* `{trend}`\n"
                        f"*1h Trend:* `{trend}`\n"
                        f"*Confidence:* `{confidence}%` {confidence_bar(confidence)}\n"
                        f"*Volatility:* `High 🌪️`\n"
                        f"*Time:* `{timestamp.strftime('%Y-%m-%d %H:%M UTC')}`"
                    )

                    logging.info(f"{symbol} → {signal} ({confidence}%)")
                    send_telegram_message(message)

            except Exception as e:
                logging.error(f"Błąd dla {symbol}: {str(e)}")

        time.sleep(CHECK_INTERVAL)

if __name__ == '__main__':
    main()