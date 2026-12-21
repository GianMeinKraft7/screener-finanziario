import yfinance as yf
import pandas as pd
import logging
from typing import Optional, Dict, Any
from providers.base import PriceProvider, QuoteProvider, FundamentalsProvider

class YFinanceFallbackProvider(PriceProvider, QuoteProvider, FundamentalsProvider):
    def fetch_daily_candles(self, tickers: list[str]) -> Dict[str, pd.DataFrame]:
        if not tickers:
            return {}
        logging.info(f"Fallback yfinance: scaricamento dati per {len(tickers)} ticker...")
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
            logging.error(f"Fallback yfinance fallito: {e}")
            return {}

        ticker_data = {}
        if df_all is None or df_all.empty:
            return ticker_data

        for t in tickers:
            try:
                if isinstance(df_all.columns, pd.MultiIndex):
                    lvl0 = df_all.columns.get_level_values(0)
                    if t in lvl0:
                        t_df = df_all[t].copy()
                    else:
                        lvl1 = df_all.columns.get_level_values(1)
                        if t in lvl1:
                            t_df = df_all.xs(t, level=1, axis=1).copy()
                        else:
                            continue
                else:
                    t_df = df_all.copy()

                if 'Close' in t_df.columns:
                    t_df = t_df.dropna(subset=['Close'])
                    if len(t_df) >= 30:
                        ticker_data[t] = t_df
            except Exception:
                pass
        return ticker_data

    def fetch_quote(self, ticker: str) -> Optional[Dict[str, Any]]:
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(period="2d")
            if not hist.empty:
                last_row = hist.iloc[-1]
                prev_close = float(hist.iloc[-2]['Close']) if len(hist) > 1 else float(last_row['Close'])
                price = float(last_row['Close'])
                change = price - prev_close
                change_pct = (change / prev_close) * 100 if prev_close else 0.0
                return {
                    "ticker": ticker,
                    "price": price,
                    "change": change,
                    "change_pct": change_pct,
                    "high": float(last_row['High']),
                    "low": float(last_row['Low']),
                    "open": float(last_row['Open']),
                    "prev_close": prev_close,
                    "timestamp": pd.Timestamp.now().isoformat(),
                    "source": "yfinance"
                }
        except Exception as e:
            logging.warning(f"Fallback yfinance quote fallita per {ticker}: {e}")
        return None

    def fetch_fundamentals(self, ticker: str) -> Optional[Dict[str, Any]]:
        try:
            tk = yf.Ticker(ticker)
            info = tk.info or {}
            return {
                "ticker": ticker,
                "name": info.get('shortName') or info.get('longName') or ticker,
                "sector": info.get('sector') or '',
                "dividend_yield": info.get('dividendYield'),
                "trailing_eps": info.get('trailingEps'),
                "forward_pe": info.get('forwardPE'),
                "target_mean_price": info.get('targetMeanPrice'),
                "source": "yfinance"
            }
        except Exception as e:
            logging.warning(f"Fallback yfinance fundamentals fallita per {ticker}: {e}")
        return None
