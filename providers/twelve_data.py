import requests
import pandas as pd
import logging
from datetime import datetime
from providers.base import PriceProvider
from providers.rate_limiter import rate_limited, retry_with_backoff
from db.database import get_api_usage, increment_api_usage

class TwelveDataPriceProvider(PriceProvider):
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.twelvedata.com"

    @rate_limited(max_calls_per_min=8)
    @retry_with_backoff(retries=3, backoff_in_seconds=2)
    def _fetch_batch(self, symbols: str) -> dict:
        today_str = datetime.now().strftime("%Y-%m-%d")
        used = get_api_usage("twelve_data", today_str)

        # Conta quanti simboli ci sono nella richiesta batch (separati da virgola)
        count = len(symbols.split(","))
        if used + count > 800:
            raise Exception("Limite giornaliero di 800 crediti Twelve Data raggiunto!")

        url = f"{self.base_url}/time_series"
        params = {
            "symbol": symbols,
            "interval": "1day",
            "outputsize": 250, # circa 1 anno di trading days
            "apikey": self.api_key,
            "format": "JSON"
        }

        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()

        increment_api_usage("twelve_data", today_str, count)
        return data

    def fetch_daily_candles(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        if not api_key := self.api_key:
            logging.warning("Twelve Data API Key non configurata.")
            return {}

        ticker_data = {}
        # Twelve Data permette batch di simboli separati da virgola (es. "AAPL,MSFT,NVDA")
        # Raggruppiamo in gruppi da max 8 simboli per stare sicuri
        chunk_size = 8
        for i in range(0, len(tickers), chunk_size):
            chunk = tickers[i:i + chunk_size]
            symbols_str = ",".join(chunk)
            try:
                res = self._fetch_batch(symbols_str)
                # Se è un singolo simbolo o un dizionario di dizionari
                if len(chunk) == 1:
                    t = chunk[0]
                    if "values" in res:
                        df = pd.DataFrame(res["values"])
                        df["datetime"] = pd.to_datetime(df["datetime"])
                        df.set_index("datetime", inplace=True)
                        for col in ["open", "high", "low", "close", "volume"]:
                            df[col] = pd.to_numeric(df[col], errors="coerce")
                        df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
                        ticker_data[t] = df.sort_index()
                else:
                    for t in chunk:
                        if t in res and "values" in res[t]:
                            df = pd.DataFrame(res[t]["values"])
                            df["datetime"] = pd.to_datetime(df["datetime"])
                            df.set_index("datetime", inplace=True)
                            for col in ["open", "high", "low", "close", "volume"]:
                                df[col] = pd.to_numeric(df[col], errors="coerce")
                            df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}, inplace=True)
                            ticker_data[t] = df.sort_index()
            except Exception as e:
                logging.error(f"Errore Twelve Data batch {symbols_str}: {e}")

        return ticker_data
