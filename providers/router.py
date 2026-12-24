import pandas as pd
import logging
from typing import Optional, Dict, Any
from datetime import datetime, timedelta
from db.database import get_connection, init_db
from providers.base import PriceProvider, QuoteProvider, FundamentalsProvider
from providers.twelve_data import TwelveDataPriceProvider
from providers.finnhub import FinnhubQuoteProvider
from providers.sec_edgar import SecEdgarFundamentalsProvider
from providers.yfinance_fallback import YFinanceFallbackProvider

class DataRouter:
    def __init__(self):
        init_db()
        self.price_provider: Optional[PriceProvider] = None
        self.quote_provider: Optional[QuoteProvider] = None
        self.fundamentals_provider: Optional[FundamentalsProvider] = None
        self.fallback_provider = YFinanceFallbackProvider()
        self._init_providers()

    def _init_providers(self):
        from config.settings import Settings

        if Settings.TWELVE_DATA_API_KEY:
            self.price_provider = TwelveDataPriceProvider(Settings.TWELVE_DATA_API_KEY)
        else:
            logging.warning("Twelve Data non configurata, usa solo fallback.")

        if Settings.FINNHUB_API_KEY:
            self.quote_provider = FinnhubQuoteProvider(Settings.FINNHUB_API_KEY)
        else:
            logging.warning("Finnhub non configurato, usa solo fallback.")

        if Settings.SEC_USER_AGENT_NAME and Settings.SEC_USER_AGENT_EMAIL:
            self.fundamentals_provider = SecEdgarFundamentalsProvider(
                Settings.get_sec_user_agent()
            )
        else:
            logging.warning("SEC EDGAR non configurato (User-Agent mancante).")

    def get_cached_candles(self, ticker: str, days_back: int = 250) -> Optional[pd.DataFrame]:
        conn = get_connection()
        cursor = conn.cursor()
        cutoff = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        cursor.execute(
            "SELECT date, open, high, low, close, volume FROM candles WHERE ticker = ? AND date >= ? ORDER BY date ASC",
            (ticker, cutoff)
        )
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return None

        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"])
        df.set_index("date", inplace=True)
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_index()

    def cache_candles(self, ticker: str, df: pd.DataFrame):
        conn = get_connection()
        cursor = conn.cursor()
        for date, row in df.iterrows():
            cursor.execute("""
                INSERT OR REPLACE INTO candles (ticker, date, open, high, low, close, volume, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'twelve_data', ?)
            """, (ticker, date.strftime("%Y-%m-%d"), row["Open"], row["High"], row["Low"], row["Close"], row["Volume"], datetime.now().isoformat()))
        conn.commit()
        conn.close()

    def fetch_candles_with_fallback(self, tickers: list[str]) -> Dict[str, pd.DataFrame]:
        if not self.price_provider:
            logging.warning("Nessun provider Price configurato, usa solo fallback yfinance.")
            return self.fallback_provider.fetch_daily_candles(tickers)

        cached_candles = {}
        missing_tickers = []

        for ticker in tickers:
            df = self.get_cached_candles(ticker, days_back=250)
            if df is not None and len(df) >= 30:
                cached_candles[ticker] = df
            else:
                missing_tickers.append(ticker)

        logging.info(f"Cached: {len(cached_candles)}/{len(tickers)} tickers. Scarico i mancanti: {len(missing_tickers)}")

        if missing_tickers:
            try:
                new_candles = self.price_provider.fetch_daily_candles(missing_tickers)
                for ticker, df in new_candles.items():
                    if df is not None and len(df) >= 30:
                        cached_candles[ticker] = df
                        self.cache_candles(ticker, df)
            except Exception as e:
                logging.error(f"Errore provider principale Price: {e}. Usa fallback yfinance.")

            # Fallback yfinance in un UNICO batch per tutti i ticker ancora mancanti
            # (anche quando il provider principale ritorna {} senza sollevare eccezioni)
            still_missing = [t for t in missing_tickers if t not in cached_candles]
            if still_missing:
                logging.info(f"Fallback yfinance batch per {len(still_missing)} ticker rimanenti...")
                try:
                    yf_candles = self.fallback_provider.fetch_daily_candles(still_missing)
                    for ticker, df in yf_candles.items():
                        if df is not None and len(df) >= 30:
                            cached_candles[ticker] = df
                            self.cache_candles(ticker, df)
                except Exception as e:
                    logging.error(f"Errore fallback yfinance batch: {e}")

        return cached_candles

    def fetch_quotes_batch(self, tickers: list[str]) -> Dict[str, Any]:
        """Scarica i prezzi correnti in bulk per risparmiare tempo se Finnhub manca."""
        quotes = {}
        remaining = []

        if self.quote_provider:
            for t in tickers:
                q = self.quote_provider.fetch_quote(t)
                if q: quotes[t] = q
                else: remaining.append(t)
        else:
            remaining = tickers

        if remaining:
            # Fallback yfinance in batch (molto più veloce)
            try:
                import yfinance as yf
                data = yf.download(remaining, period="1d", interval="1m", group_by="ticker", progress=False, threads=True)
                for t in remaining:
                    try:
                        df = data[t] if len(remaining) > 1 else data
                        if not df.empty:
                            last_price = float(df['Close'].iloc[-1])
                            prev_close = float(df['Open'].iloc[0]) # Approssimazione rapida
                            quotes[t] = {
                                "ticker": t, "price": last_price,
                                "change": last_price - prev_close,
                                "change_pct": ((last_price/prev_close)-1)*100 if prev_close else 0,
                                "source": "yfinance_batch"
                            }
                    except: pass
            except: pass
        return quotes

    def fetch_quote_with_fallback(self, ticker: str) -> Optional[Dict[str, Any]]:
        if self.quote_provider:
            quote = self.quote_provider.fetch_quote(ticker)
            if quote:
                return quote

        logging.warning(f"Finnhub non disponibile per {ticker}, usa fallback yfinance.")
        return self.fallback_provider.fetch_quote(ticker)

    def fetch_fundamentals_with_fallback(self, ticker: str) -> Optional[Dict[str, Any]]:
        if self.fundamentals_provider:
            fundamentals = self.fundamentals_provider.fetch_fundamentals(ticker)
            if fundamentals:
                return fundamentals

        logging.warning(f"SEC EDGAR non disponibile per {ticker}, usa fallback yfinance.")
        return self.fallback_provider.fetch_fundamentals(ticker)
