import pandas as pd
import numpy as np

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola tutti gli indicatori tecnici usando pandas e numpy:
    - SMA 20/50/200, EMA 20/50/200
    - RSI (14)
    - Stocastico slow (14, 3, 3) e fast (9, 6)
    - StochRSI (14)
    - Bande di Bollinger (20, 2)
    - MACD (12, 26, 9)
    - ATR (14), ADX (14)
    - CCI (14), Ultimate Oscillator, ROC, Williams %R, Bull/Bear Power
    """
    if df is None or len(df) < 30:
        return None

    df = df.copy()
    close = df['Close']
    high = df['High']
    low = df['Low']

    # --- SMA 20/50/200 ---
    df['SMA20'] = close.rolling(20).mean()
    df['SMA50'] = close.rolling(50).mean()
    df['SMA200'] = close.rolling(200).mean()

    # --- EMA 20/50/200 ---
    df['EMA20'] = close.ewm(span=20, adjust=False).mean()
    df['EMA50'] = close.ewm(span=50, adjust=False).mean()
    df['EMA200'] = close.ewm(span=200, adjust=False).mean()

    # --- RSI (14) - Smoothing di Wilder ---
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    df['RSI'] = 100 - (100 / (1 + rs))

    # --- Stocastico slow (14, 3, 3) ---
    ll14 = low.rolling(14).min()
    hh14 = high.rolling(14).max()
    raw_k14 = 100 * (close - ll14) / (hh14 - ll14 + 1e-10)
    df['STOCH_K'] = raw_k14.rolling(3).mean()
    df['STOCH_D'] = df['STOCH_K'].rolling(3).mean()

    # --- Stocastico fast (9, 6) ---
    ll9 = low.rolling(9).min()
    hh9 = high.rolling(9).max()
    df['STOCH96_K'] = 100 * (close - ll9) / (hh9 - ll9 + 1e-10)
    df['STOCH96_D'] = df['STOCH96_K'].rolling(6).mean()

    # --- StochRSI (14) ---
    rsi_min = df['RSI'].rolling(14).min()
    rsi_max = df['RSI'].rolling(14).max()
    df['STOCHRSI'] = 100 * (df['RSI'] - rsi_min) / (rsi_max - rsi_min + 1e-10)

    # --- Bande di Bollinger (20, 2) ---
    df['BB_Mid'] = close.rolling(window=20).mean()
    df['BB_Std'] = close.rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + (2 * df['BB_Std'])
    df['BB_Lower'] = df['BB_Mid'] - (2 * df['BB_Std'])

    # --- MACD (12, 26, 9) ---
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # --- ATR (14) ---
    high_low = high - low
    high_cp = (high - close.shift(1)).abs()
    low_cp = (low - close.shift(1)).abs()
    tr = pd.concat([high_low, high_cp, low_cp], axis=1).max(axis=1)
    df['ATR'] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    # --- ADX (14) ---
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm_s = pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    minus_dm_s = pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    plus_di = 100 * (plus_dm_s / (df['ATR'] + 1e-10))
    minus_di = 100 * (minus_dm_s / (df['ATR'] + 1e-10))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    df['ADX'] = dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    # --- CCI (14) ---
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(14).mean()
    mean_dev = (tp - sma_tp).abs().rolling(14).mean()
    df['CCI'] = (tp - sma_tp) / (0.015 * mean_dev + 1e-10)

    df['HH14'] = hh14
    df['LL14'] = ll14

    # --- Ultimate Oscillator (7, 14, 28) ---
    true_low = pd.concat([low, close.shift(1)], axis=1).min(axis=1)
    buying_pressure = close - true_low
    true_range = pd.concat([high, close.shift(1)], axis=1).max(axis=1) - true_low
    avg7 = buying_pressure.rolling(7).sum() / (true_range.rolling(7).sum() + 1e-10)
    avg14 = buying_pressure.rolling(14).sum() / (true_range.rolling(14).sum() + 1e-10)
    avg28 = buying_pressure.rolling(28).sum() / (true_range.rolling(28).sum() + 1e-10)
    df['UO'] = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7

    # --- ROC (12) ---
    df['ROC'] = 100 * (close / close.shift(12) - 1)

    # --- Williams %R (14) ---
    df['WPR'] = -100 * (hh14 - close) / (hh14 - ll14 + 1e-10)

    # --- Bull/Bear Power (13) [Elder] ---
    ema13 = close.ewm(span=13, adjust=False).mean()
    df['BULL'] = high - ema13
    df['BEAR'] = low - ema13

    return df
