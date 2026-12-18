import os
import json
import logging
import requests as req_lib
import pandas as pd
import numpy as np
import yfinance as yf

# Carica .env se esiste (per uso locale senza configurare variabili d'ambiente di sistema)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Configurazione Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def fetch_data(tickers):
    """
    Scarica i dati storici a 1 anno per tutti i ticker in un'unica chiamata bulk via yfinance.
    Gestisce in modo sicuro MultiIndex, ticker delistati ed errori di rete senza bloccare l'esecuzione.
    """
    if not tickers:
        return {}

    logging.info(f"Scaricamento dati bulk per {len(tickers)} ticker via yfinance...")
    try:
        df_all = yf.download(
            tickers=tickers,
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False
        )
    except Exception as e:
        logging.error(f"Errore nello scaricamento dati yfinance: {e}")
        return {}

    ticker_data = {}
    if df_all is None or df_all.empty:
        logging.warning("Nessun dato scaricato da yfinance (DataFrame vuoto).")
        return ticker_data

    for t in tickers:
        try:
            if isinstance(df_all.columns, pd.MultiIndex):
                lvl0 = df_all.columns.get_level_values(0)
                if t in lvl0:
                    # Struttura (ticker, colonna)
                    t_df = df_all[t].copy()
                else:
                    lvl1 = df_all.columns.get_level_values(1)
                    if t in lvl1:
                        # Struttura (colonna, ticker)
                        t_df = df_all.xs(t, level=1, axis=1).copy()
                    else:
                        logging.warning(f"Ticker '{t}': nessun dato trovato (delistato o errore di rete).")
                        continue
            else:
                # Un solo ticker: colonne semplici
                t_df = df_all.copy()

            if 'Close' not in t_df.columns:
                logging.warning(f"Ticker '{t}': colonna 'Close' mancante, saltato.")
                continue

            t_df = t_df.dropna(subset=['Close'])
            if len(t_df) >= 30:
                ticker_data[t] = t_df
            else:
                logging.warning(f"Ticker '{t}' ignorato: dati insufficienti ({len(t_df)} barre).")
        except Exception as e:
            logging.warning(f"Errore elaborazione ticker '{t}': {e}")

    return ticker_data


def calculate_indicators(df):
    """
    Calcola tutti gli indicatori tecnici usando unicamente pandas e numpy:
    - SMA 20/50/200, EMA 20/50/200
    - RSI (14)
    - Stocastico slow (14, 3, 3) e fast (9, 6)
    - StochRSI (14)
    - Bande di Bollinger (20, 2)
    - MACD (12, 26, 9)
    - ATR (14), ADX (14)
    - CCI (14)
    - Highest High / Lowest Low (14)
    - Ultimate Oscillator (7, 14, 28)
    - ROC (12)
    - Williams %R (14)
    - Bull/Bear Power (13) [Elder]
    """
    if len(df) < 30:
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
    df['STOCH_K'] = raw_k14.rolling(3).mean()          # %K lento
    df['STOCH_D'] = df['STOCH_K'].rolling(3).mean()    # %D lento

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

    # --- Highest High / Lowest Low (14) ---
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


def compute_pivots(prev_row):
    """
    Punti pivot di livello calcolati sulla candela precedente (giornaliera):
    classici (floor) e a Fibonacci. Ritorna dizionario P, R1-R3, S1-S3.
    """
    h = float(prev_row['High'])
    l = float(prev_row['Low'])
    c = float(prev_row['Close'])
    p = (h + l + c) / 3.0
    rng = h - l

    classic = {
        'P': p,
        'R1': 2 * p - l,
        'S1': 2 * p - h,
        'R2': p + rng,
        'S2': p - rng,
        'R3': h + 2 * (p - l),
        'S3': l - 2 * (h - p),
    }
    fib = {
        'P': p,
        'R1': p + 0.382 * rng,
        'S1': p - 0.382 * rng,
        'R2': p + 0.618 * rng,
        'S2': p - 0.618 * rng,
        'R3': p + rng,
        'S3': p - rng,
    }
    return {'classic': classic, 'fib': fib}


def check_level1(df, signal_type):
    """
    Filtro Matematico (Livello 1):
    - SELL (portafoglio): RSI > 70 OR Prezzo >= BB Sup OR MACD Bearish Crossover OR Divergenza Ribassista RSI
    - BUY (watchlist): Trend rialzista (Prezzo > EMA50 > EMA200 AND ADX > 20) AND Timing (RSI < 30 OR Prezzo <= BB Inf OR MACD Bullish Crossover)
    """
    if df is None or len(df) < 30:
        return None, []

    last = df.iloc[-1]
    prev = df.iloc[-2]

    curr_price = float(last['Close'])
    curr_rsi = float(last['RSI'])
    curr_ema50 = float(last['EMA50'])
    curr_ema200 = float(last['EMA200'])
    curr_adx = float(last['ADX'])
    curr_bb_upper = float(last['BB_Upper'])
    curr_bb_lower = float(last['BB_Lower'])
    curr_atr = float(last['ATR'])

    # MACD Crossovers
    macd_bullish = (prev['MACD'] <= prev['MACD_Signal']) and (last['MACD'] > last['MACD_Signal'])
    macd_bearish = (prev['MACD'] >= prev['MACD_Signal']) and (last['MACD'] < last['MACD_Signal'])

    # Supporto e Resistenza statici (ultimi 30 giorni di trading)
    last_30 = df.iloc[-30:]
    support_30 = float(last_30['Low'].min())
    resistance_30 = float(last_30['High'].max())

    # Stop Loss dinamico (Prezzo - 2 * ATR)
    stop_loss = curr_price - (2 * curr_atr)

    # Divergenza Ribassista RSI (ultimi 14 giorni):
    # Prezzo vicino al massimo a 14gg (entro 2%) ma RSI in calo rispetto al suo massimo a 14gg con RSI > 60
    last_14 = df.iloc[-14:]
    max_price_14 = float(last_14['High'].max())
    max_rsi_14 = float(last_14['RSI'].max())
    max_rsi_idx = last_14['RSI'].idxmax()

    price_near_max = curr_price >= (0.98 * max_price_14)
    rsi_declining = (curr_rsi < max_rsi_14 - 1.5) and (max_rsi_idx != last.name)
    rsi_bearish_div = price_near_max and rsi_declining and (curr_rsi > 60.0)

    reasons = []

    if signal_type == 'SELL':
        if curr_rsi > 70:
            reasons.append(f"RSI Ipercomprato ({curr_rsi:.1f} > 70)")
        if curr_price >= curr_bb_upper:
            reasons.append(f"Prezzo sopra Banda Sup. Bollinger ({curr_price:.2f} >= {curr_bb_upper:.2f})")
        if macd_bearish:
            reasons.append("Crossover MACD Bearish")
        if rsi_bearish_div:
            reasons.append(f"Divergenza Ribassista RSI (RSI {curr_rsi:.1f} vs Max {max_rsi_14:.1f})")

        if reasons:
            return {
                'signal': 'SELL',
                'price': curr_price,
                'rsi': curr_rsi,
                'ema50': curr_ema50,
                'ema200': curr_ema200,
                'adx': curr_adx,
                'bb_upper': curr_bb_upper,
                'bb_lower': curr_bb_lower,
                'atr': curr_atr,
                'stop_loss': stop_loss,
                'support_30': support_30,
                'resistance_30': resistance_30,
                'reasons': reasons
            }, reasons

    elif signal_type == 'BUY':
        uptrend = (curr_price > curr_ema50 > curr_ema200) and (curr_adx > 20)

        timing_rsi = curr_rsi < 30
        timing_bb = curr_price <= curr_bb_lower

        if timing_rsi:
            reasons.append(f"RSI Ipervenduto ({curr_rsi:.1f} < 30)")
        if timing_bb:
            reasons.append(f"Prezzo sotto Banda Inf. Bollinger ({curr_price:.2f} <= {curr_bb_lower:.2f})")
        if macd_bullish:
            reasons.append("Crossover MACD Bullish")

        if uptrend and (timing_rsi or timing_bb or macd_bullish):
            return {
                'signal': 'BUY',
                'price': curr_price,
                'rsi': curr_rsi,
                'ema50': curr_ema50,
                'ema200': curr_ema200,
                'adx': curr_adx,
                'bb_upper': curr_bb_upper,
                'bb_lower': curr_bb_lower,
                'atr': curr_atr,
                'stop_loss': stop_loss,
                'support_30': support_30,
                'resistance_30': resistance_30,
                'reasons': reasons
            }, reasons

    return None, []


def check_level2_groq(ticker, l1_data, api_key):
    """
    Filtro Livello 2 (IA via Groq API).
    Usa 'openai/gpt-oss-120b' con fallback su 'llama-3.3-70b-versatile'.
    Richiede JSON con confirmed, confidence, reason.
    """
    if not api_key:
        logging.info(f"[DRY-RUN] GROQ_API_KEY non impostata. Simulazione IA confermata per {ticker}.")
        return {
            'confirmed': True,
            'confidence': 85,
            'reason': "Test locale senza API Groq: segnale confermato in simulazione."
        }

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
    except Exception as e:
        logging.error(f"Errore caricamento client Groq: {e}")
        return {'confirmed': False, 'confidence': 0, 'reason': f"Errore client Groq: {e}"}

    prompt = f"""Sei un analista quantitativo di mercato. Valuta la validità del seguente segnale operativo.

Ticker: {ticker}
Tipo Segnale: {l1_data['signal']}
Prezzo Attuale: {l1_data['price']:.2f}
RSI (14): {l1_data['rsi']:.1f}
EMA 50: {l1_data['ema50']:.2f} | EMA 200: {l1_data['ema200']:.2f}
ADX (14): {l1_data['adx']:.1f}
Stop-Loss Dinamico (2xATR): {l1_data['stop_loss']:.2f}
Supporto 30gg: {l1_data['support_30']:.2f} | Resistenza 30gg: {l1_data['resistance_30']:.2f}
Motivi Tecnici L1: {', '.join(l1_data['reasons'])}

Restituisci tassativamente un JSON valido con questa struttura esatta:
{{
  "confirmed": true/false,
  "confidence": int (0-100),
  "reason": "spiegazione sintetica in italiano di massimo 25 parole"
}}
"""

    models_to_try = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]

    for model in models_to_try:
        try:
            logging.info(f"Chiamata Groq API per {ticker} (modello '{model}')...")
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Sei un assistente finanziario esperto. Rispondi solo in formato JSON valido."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.2
            )
            content = response.choices[0].message.content
            data = json.loads(content)

            return {
                'confirmed': bool(data.get("confirmed", False)),
                'confidence': int(data.get("confidence", 0)),
                'reason': str(data.get("reason", "Nessuna motivazione fornita."))
            }
        except Exception as e:
            logging.warning(f"Chiamata Groq fallita con modello '{model}' per {ticker}: {e}")
            continue

    logging.error(f"Tutti i modelli Groq sono falliti per {ticker}.")
    return {'confirmed': False, 'confidence': 0, 'reason': 'Errore API Groq (tutti i modelli falliti)'}


def send_telegram_notification(alerts, bot_token, chat_id):
    """
    Invia il report formattato HTML su Telegram SOLO se c'è almeno un alert confermato.
    Se le credenziali mancano (es. dry-run locale), stampa a terminale senza andare in crash.
    """
    if not alerts:
        logging.info("Nessun alert confermato da inviare.")
        return

    lines = ["📊 <b>SCREENER FINANZIARIO - REPORT ALERT</b>\n"]

    for alert in alerts:
        ticker = alert['ticker']
        sig = alert['signal']
        emoji = "🟢 <b>BUY (ACQUISTO)</b>" if sig == "BUY" else "🔴 <b>SELL (VENDITA)</b>"

        l1 = alert['l1']
        l2 = alert['l2']

        line = (
            f"{emoji} <b>{ticker}</b>\n"
            f"💰 <b>Prezzo:</b> {l1['price']:.2f}\n"
            f"📈 <b>RSI(14):</b> {l1['rsi']:.1f} | <b>ADX(14):</b> {l1['adx']:.1f}\n"
            f"📊 <b>EMA50:</b> {l1['ema50']:.2f} | <b>EMA200:</b> {l1['ema200']:.2f}\n"
            f"🛑 <b>Stop-Loss (2xATR):</b> {l1['stop_loss']:.2f}\n"
            f"🛡 <b>Sup 30gg:</b> {l1['support_30']:.2f} | 🎯 <b>Res 30gg:</b> {l1['resistance_30']:.2f}\n"
            f"🔍 <b>Filtro L1:</b> {', '.join(l1['reasons'])}\n"
            f"🤖 <b>AI Groq ({l2['confidence']}% conf.):</b> {l2['reason']}\n"
            f"----------------------------------------"
        )
        lines.append(line)

    msg_text = "\n".join(lines)

    if not bot_token or not chat_id:
        logging.info("================ REPORT TELEGRAM (STAMPA A TERMINALE - NO CREDENZIALI) ================")
        print(msg_text)
        logging.info("========================================================================================")
        return

    logging.info("Invio notifica Telegram via API sendMessage...")
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": msg_text,
        "parse_mode": "HTML"
    }

    try:
        res = req_lib.post(url, json=payload, timeout=10)
        res.raise_for_status()
        logging.info("Notifica Telegram inviata con successo!")
        print(msg_text)
    except Exception as e:
        logging.error(f"Errore invio messaggio Telegram: {e}")
        print(msg_text)


def _safe(v, nd=2):
    """Converte in float arrotondato; None se NaN (per un JSON valido da leggere in JS)."""
    try:
        if v is None or pd.isna(v):
            return None
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def fetch_company_info(tickers):
    """
    Scarica nome azienda e dati fondamentali (renderimento previsto) per ogni ticker.
    Usa yf.Ticker().info in modo tollerante agli errori: se un ticker fallisce, si continua.
    """
    info_map = {}
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            info = tk.info or {}
            info_map[t] = {
                'name': info.get('shortName') or info.get('longName') or t,
                'sector': info.get('sector') or '',
                # Rendimento previsto (forward): dividend yield + crescita utili attesa
                'dividend_yield': info.get('dividendYield'),
                'trailing_eps': info.get('trailingEps'),
                'forward_pe': info.get('forwardPE'),
                'target_mean_price': info.get('targetMeanPrice'),
            }
        except Exception as e:
            logging.warning(f"Info non disponibili per '{t}': {e}")
            info_map[t] = {'name': t, 'sector': '', 'dividend_yield': None,
                           'trailing_eps': None, 'forward_pe': None, 'target_mean_price': None}
    return info_map


def estimate_expected_return(price, info, l1_signal, atr):
    """
    Stima il rendimento previsto % combinando:
    - target degli analisti (targetMeanPrice), se disponibile
    - proiezione tecnica: distanza dalla resistenza a 30gg, pesata sulla confidenza del trend (ADX)
    Ritorna (expected_return_pct, reliability_pct).
    """
    expected = None
    # 1) Target analisti
    tgt = info.get('target_mean_price')
    if tgt and price and price > 0:
        expected = (float(tgt) / price - 1) * 100

    # 2) Proiezione tecnica: resistenza 30gg con peso ADX (se il target manca o è meno realistico)
    if l1_signal and l1_signal.get('resistance_30') and price:
        tech = (l1_signal['resistance_30'] / price - 1) * 100
        adx = l1_signal.get('adx', 0) or 0
        tech_weighted = tech * min(adx / 50, 1.0)  # max peso quando ADX >= 50
        expected = tech_weighted if expected is None else (0.6 * expected + 0.4 * tech_weighted)

    if expected is None:
        expected = 0.0

    # Affidabilità: ADX (forza trend) + conferma L2 + moderazione della stima
    reliability = 50.0
    if l1_signal:
        adx = l1_signal.get('adx', 0) or 0
        reliability += min(adx, 40) * 0.5          # fino a +20 da ADX
        rsi = l1_signal.get('rsi', 50) or 50
        if l1_signal.get('signal') == 'BUY':
            reliability += 10 if rsi < 40 else 4   # timing ipervenduto più affidabile
        else:
            reliability += 10 if rsi > 65 else 4
    # Penalizza stime estreme (poco credibili)
    if abs(expected) > 60:
        reliability -= 15
    elif abs(expected) > 35:
        reliability -= 7
    reliability = max(5, min(95, reliability))
    return round(expected, 2), round(reliability, 1)


def build_dashboard_json(ticker_data, portafoglio, watchlist, confirmed_alerts, pending_alerts, info_map=None):
    """
    Costruisce il JSON della dashboard con TUTTI i titoli analizzati e TUTTI gli indicatori.
    Segnale: BUY/SELL se confermato dall'IA, 'watch' se supera solo il filtro matematico L1,
    '' se nessun segnale.
    """
    confirmed_map = {a['ticker']: a for a in confirmed_alerts}
    pending_map = {p['ticker']: p for p in pending_alerts}
    info_map = info_map or {}

    rows = []
    for ticker, df in ticker_data.items():
        df_ind = calculate_indicators(df)
        if df_ind is None:
            continue

        last = df_ind.iloc[-1]
        prev = df_ind.iloc[-2]
        prev_close = float(df_ind['Close'].iloc[-2]) if len(df_ind) > 1 else float(last['Close'])
        price = float(last['Close'])
        change_pct = ((price - prev_close) / prev_close * 100) if prev_close else 0.0

        l1 = None
        if ticker in portafoglio:
            l1, _ = check_level1(df_ind, signal_type='SELL')
        if l1 is None and ticker in watchlist:
            l1, _ = check_level1(df_ind, signal_type='BUY')

        signal = ''
        reason = ''
        if ticker in confirmed_map:
            signal = confirmed_map[ticker]['signal']
            reason = f"{', '.join(confirmed_map[ticker]['l1']['reasons'])} — IA: {confirmed_map[ticker]['l2']['reason']}"
        elif ticker in pending_map:
            signal = 'watch'
            reason = ', '.join(pending_map[ticker]['reasons'])

        pivots = compute_pivots(prev)

        # Nome azienda, rendimento previsto e affidabilità
        info = info_map.get(ticker, {})
        atr_val = 0.0 if pd.isna(last['ATR']) else float(last['ATR'])
        expected_ret, reliability = estimate_expected_return(price, info, l1, atr_val)

        rows.append({
            'ticker': ticker,
            'name': info.get('name', ticker),
            'sector': info.get('sector', ''),
            'list': 'portafoglio' if ticker in portafoglio else 'watchlist',
            'price': round(price, 2),
            'change_pct': round(change_pct, 2),
            'signal': signal,
            'reason': reason,
            'expected_return': expected_ret,
            'reliability': reliability,
            'dividend_yield': _safe(info.get('dividend_yield'), 2),
            # Medie mobili
            'sma20': _safe(last['SMA20']), 'sma50': _safe(last['SMA50']), 'sma200': _safe(last['SMA200']),
            'ema20': _safe(last['EMA20']), 'ema50': _safe(last['EMA50']), 'ema200': _safe(last['EMA200']),
            # Oscillatori
            'rsi': _safe(last['RSI'], 1),
            'stoch_k': _safe(last['STOCH_K'], 1), 'stoch_d': _safe(last['STOCH_D'], 1),
            'stoch96_k': _safe(last['STOCH96_K'], 1), 'stoch96_d': _safe(last['STOCH96_D'], 1),
            'stochrsi': _safe(last['STOCHRSI'], 1),
            'cci': _safe(last['CCI'], 1),
            'uo': _safe(last['UO'], 1),
            'wpr': _safe(last['WPR'], 1),
            'roc': _safe(last['ROC'], 2),
            # Trend
            'adx': _safe(last['ADX'], 1),
            'macd': _safe(last['MACD'], 3), 'macd_signal': _safe(last['MACD_Signal'], 3),
            'bull': _safe(last['BULL'], 2), 'bear': _safe(last['BEAR'], 2),
            # Volatilità e range
            'atr': _safe(last['ATR'], 2),
            'hh14': _safe(last['HH14']), 'll14': _safe(last['LL14']),
            'support30': _safe(df_ind['Low'].iloc[-30:].min()),
            'resistance30': _safe(df_ind['High'].iloc[-30:].max()),
            'stop_loss': _safe(price - 2 * atr_val) if atr_val else None,
            # Pivot (classici e Fibonacci)
            'pivots_classic': {k: _safe(v) for k, v in pivots['classic'].items()},
            'pivots_fib': {k: _safe(v) for k, v in pivots['fib'].items()},
        })

    dashboard = {
        'updated_utc': pd.Timestamp.now(tz='UTC').strftime('%d/%m/%Y %H:%M UTC'),
        'rows': rows
    }
    return dashboard


def main():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if not os.path.exists(config_path):
        logging.error("File config.json non trovato!")
        return

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    portafoglio = config.get("portafoglio", [])
    watchlist = config.get("watchlist", [])

    # Dedup preservando l'ordine
    all_tickers = list(dict.fromkeys(portafoglio + watchlist))
    if not all_tickers:
        logging.info("Nessun ticker configurato in config.json.")
        return

    groq_api_key = os.getenv("GROQ_API_KEY")
    telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")

    ticker_data = fetch_data(all_tickers)
    alerts = []
    pending_alerts = []

    # Nome azienda + fondamentali per la dashboard (solo titoli con dati validi)
    info_map = {}
    if ticker_data:
        logging.info(f"Scaricamento info aziende per {len(ticker_data)} titoli...")
        info_map = fetch_company_info(list(ticker_data.keys()))

    for ticker, df in ticker_data.items():
        try:
            df_ind = calculate_indicators(df)
            if df_ind is None:
                continue

            is_portafoglio = ticker in portafoglio
            is_watchlist = ticker in watchlist

            l1_result = None
            if is_portafoglio:
                l1_result, _ = check_level1(df_ind, signal_type='SELL')
            if not l1_result and is_watchlist:
                l1_result, _ = check_level1(df_ind, signal_type='BUY')

            if l1_result:
                logging.info(f"Ticker '{ticker}' ha superato il Filtro L1 ({l1_result['signal']}). Motivazioni: {l1_result['reasons']}")

                # Filtro Livello 2 (IA Groq)
                l2_result = check_level2_groq(ticker, l1_result, groq_api_key)

                # Scarta segnali con confirmed == False o confidence < 65
                if l2_result['confirmed'] and l2_result['confidence'] >= 65:
                    logging.info(f"Ticker '{ticker}' CONFERMATO da IA (confidence: {l2_result['confidence']}%).")
                    alerts.append({
                        'ticker': ticker,
                        'signal': l1_result['signal'],
                        'l1': l1_result,
                        'l2': l2_result
                    })
                else:
                    logging.info(f"Ticker '{ticker}' SCARTATO da IA (confirmed={l2_result['confirmed']}, confidence={l2_result['confidence']}%).")
                    pending_alerts.append({'ticker': ticker, 'reasons': l1_result['reasons']})
        except Exception as e:
            logging.warning(f"Errore analisi ticker '{ticker}': {e}")

    send_telegram_notification(alerts, telegram_bot_token, telegram_chat_id)

    # Salva il JSON della dashboard (tutti i titoli, non solo gli alert)
    try:
        dashboard = build_dashboard_json(ticker_data, portafoglio, watchlist, alerts, pending_alerts, info_map)
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dashboard, f, ensure_ascii=False)
        logging.info(f"Dashboard aggiornata: {out_path} ({len(dashboard['rows'])} titoli).")
    except Exception as e:
        logging.error(f"Errore creazione dashboard.json: {e}")


if __name__ == "__main__":
    main()
