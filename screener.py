import os
import json
import logging
import requests as req_lib
import pandas as pd
import numpy as np

from config.settings import Settings
from providers.router import DataRouter
from indicators.calculator import calculate_indicators

# Configurazione Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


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
    - BUY (watchlist): Trend rialzista (Prezzo > EMA50 > EMA200 AND ADX > 20) AND Timing (RSI < 35 OR Prezzo <= BB Inf OR MACD Bullish Crossover)
    - NOVITÀ: Esclusione acquisti vicino ai massimi storici (top 8% di periodo) e RSI sopra 55 (ipercomprato).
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
        # --- NUOVI CONTROLLI ANTI-MASSIMO E ANTI-IOPERCOMprato ---
        # 1. Escludi se il prezzo è prossimo ai massimi di 250 giorni (top 8% del periodo)
        high_250d = float(df['High'].max())
        is_near_high = curr_price >= (0.92 * high_250d)  # Se prezzo >= 92% del massimo di 250 giorni, scarta

        # 2. Escludi se l'RSI è in ipercomprato (>= 55)
        is_overbought_rsi = curr_rsi >= 55.0

        if is_near_high or is_overbought_rsi:
            logging.info(f"Ticker scartato L1: prezzo vicino ad alti storici ({curr_price:.2f} vs max {high_250d:.2f}) o RSI overbought ({curr_rsi:.1f}).")
            return None, []

        # Fine controlli anti-massimo/ipercomprato

        uptrend = (curr_price > curr_ema50 > curr_ema200) and (curr_adx > 20)
        timing_rsi = curr_rsi < 35   # RSO moderato/ipervenduto (prima 30, ora 35 per maggiore flessibilità ma comunque sicuro)
        timing_bb = curr_price <= curr_bb_lower

        if timing_rsi:
            reasons.append(f"RSI Ipervenduto ({curr_rsi:.1f} < 35)")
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

    return {'confirmed': False, 'confidence': 0, 'reason': 'Errore API Groq (tutti i modelli falliti)'}


def send_telegram_notification(alerts, bot_token, chat_id):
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
        print(msg_text)
        return

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg_text, "parse_mode": "HTML"}

    try:
        res = req_lib.post(url, json=payload, timeout=10)
        res.raise_for_status()
        logging.info("Notifica Telegram inviata con successo!")
    except Exception as e:
        logging.error(f"Errore invio messaggio Telegram: {e}")


def _safe(v, nd=2):
    try:
        if v is None or pd.isna(v):
            return None
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def estimate_expected_return(price, info, l1_signal, atr):
    expected = None
    tgt = info.get('target_mean_price')
    if tgt and price and price > 0:
        expected = (float(tgt) / price - 1) * 100

    if l1_signal and l1_signal.get('resistance_30') and price:
        tech = (l1_signal['resistance_30'] / price - 1) * 100
        adx = l1_signal.get('adx', 0) or 0
        tech_weighted = tech * min(adx / 50, 1.0)
        expected = tech_weighted if expected is None else (0.6 * expected + 0.4 * tech_weighted)

    if expected is None:
        expected = 0.0

    reliability = 50.0
    if l1_signal:
        adx = l1_signal.get('adx', 0) or 0
        reliability += min(adx, 40) * 0.5
        rsi = l1_signal.get('rsi', 50) or 50
        if l1_signal.get('signal') == 'BUY':
            reliability += 10 if rsi < 40 else 4
        else:
            reliability += 10 if rsi > 65 else 4

    if abs(expected) > 60:
        reliability -= 15
    elif abs(expected) > 35:
        reliability -= 7
    reliability = max(5, min(95, reliability))
    return round(expected, 2), round(reliability, 1)


def build_dashboard_json(ticker_data, portafoglio, watchlist, confirmed_alerts, pending_alerts, router):
    confirmed_map = {a['ticker']: a for a in confirmed_alerts}
    pending_map = {p['ticker']: p for p in pending_alerts}

    # Pre-scarica tutte le quote in batch per velocità
    all_tickers = list(ticker_data.keys())
    quotes_map = router.fetch_quotes_batch(all_tickers)

    rows = []
    for ticker, df in ticker_data.items():
        df_ind = calculate_indicators(df)
        if df_ind is None:
            continue

        last = df_ind.iloc[-1]
        prev = df_ind.iloc[-2]
        prev_close = float(df_ind['Close'].iloc[-2]) if len(df_ind) > 1 else float(last['Close'])

        # Usa la quota dal batch
        quote = quotes_map.get(ticker)
        price = quote['price'] if quote and quote.get('price') else float(last['Close'])
        change_pct = quote['change_pct'] if quote else ((price - prev_close) / prev_close * 100 if prev_close else 0.0)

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

        # Fondamentali: restano per-ticker (SEC è veloce, yf è lento solo se SEC fallisce)
        info = router.fetch_fundamentals_with_fallback(ticker) or {}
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
            'sma20': _safe(last['SMA20']), 'sma50': _safe(last['SMA50']), 'sma200': _safe(last['SMA200']),
            'ema20': _safe(last['EMA20']), 'ema50': _safe(last['EMA50']), 'ema200': _safe(last['EMA200']),
            'rsi': _safe(last['RSI'], 1),
            'stoch_k': _safe(last['STOCH_K'], 1), 'stoch_d': _safe(last['STOCH_D'], 1),
            'stoch96_k': _safe(last['STOCH96_K'], 1), 'stoch96_d': _safe(last['STOCH96_D'], 1),
            'stochrsi': _safe(last['STOCHRSI'], 1),
            'cci': _safe(last['CCI'], 1),
            'uo': _safe(last['UO'], 1),
            'wpr': _safe(last['WPR'], 1),
            'roc': _safe(last['ROC'], 2),
            'adx': _safe(last['ADX'], 1),
            'macd': _safe(last['MACD'], 3), 'macd_signal': _safe(last['MACD_Signal'], 3),
            'bull': _safe(last['BULL'], 2), 'bear': _safe(last['BEAR'], 2),
            'atr': _safe(last['ATR'], 2),
            'hh14': _safe(last['HH14']), 'll14': _safe(last['LL14']),
            'support30': _safe(df_ind['Low'].iloc[-30:].min()),
            'resistance30': _safe(df_ind['High'].iloc[-30:].max()),
            'stop_loss': _safe(price - 2 * atr_val) if atr_val else None,
            'pivots_classic': {k: _safe(v) for k, v in pivots['classic'].items()},
            'pivots_fib': {k: _safe(v) for k, v in pivots['fib'].items()},
        })

    return {
        'updated_utc': pd.Timestamp.now(tz='UTC').strftime('%d/%m/%Y %H:%M UTC'),
        'rows': rows
    }


def main():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if not os.path.exists(config_path):
        logging.error("File config.json non trovato!")
        return

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    portafoglio = config.get("portafoglio", [])
    watchlist = config.get("watchlist", [])
    all_tickers = list(dict.fromkeys(portafoglio + watchlist))
    if not all_tickers:
        logging.info("Nessun ticker configurato in config.json.")
        return

    router = DataRouter()
    ticker_data = router.fetch_candles_with_fallback(all_tickers)

    alerts = []
    pending_alerts = []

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
                l2_result = check_level2_groq(ticker, l1_result, Settings.GROQ_API_KEY)

                # Scarta segnali con confirmed == False o confidence < 75 (alzato da 65 a 75 per maggiore affidabilità)
                if l2_result['confirmed'] and l2_result['confidence'] >= 75:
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

    send_telegram_notification(alerts, Settings.TELEGRAM_BOT_TOKEN, Settings.TELEGRAM_CHAT_ID)

    # Salva il JSON della dashboard (tutti i titoli, non solo gli alert)
    try:
        dashboard = build_dashboard_json(ticker_data, portafoglio, watchlist, alerts, pending_alerts, router)
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dashboard, f, ensure_ascii=False)
        logging.info(f"Dashboard aggiornata: {out_path} ({len(dashboard['rows'])} titoli).")
    except Exception as e:
        logging.error(f"Errore creazione dashboard.json: {e}")


if __name__ == "__main__":
    main()