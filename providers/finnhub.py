import requests
import logging
from typing import Optional, Dict, Any
from datetime import datetime
from providers.base import QuoteProvider
from providers.rate_limiter import rate_limited, retry_with_backoff

class FinnhubQuoteProvider(QuoteProvider):
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://finnhub.io/api/v1"

    @rate_limited(max_calls_per_min=50) # Piano free: 60/min, restiamo a 50 per margine
    @retry_with_backoff(retries=3, backoff_in_seconds=1)
    def fetch_quote(self, ticker: str) -> Optional[Dict[str, Any]]:
        if not self.api_key:
            return None

        url = f"{self.base_url}/quote"
        params = {
            "symbol": ticker,
            "token": self.api_key
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            # Finnhub /quote restituisce: c (current), d (change), dp (percent change), h (high), l (low), o (open), pc (previous close)
            if "c" in data and data["c"] is not None and data["c"] > 0:
                return {
                    "ticker": ticker,
                    "price": float(data["c"]),
                    "change": float(data.get("d", 0.0) or 0.0),
                    "change_pct": float(data.get("dp", 0.0) or 0.0),
                    "high": float(data.get("h", 0.0) or 0.0),
                    "low": float(data.get("l", 0.0) or 0.0),
                    "open": float(data.get("o", 0.0) or 0.0),
                    "prev_close": float(data.get("pc", 0.0) or 0.0),
                    "timestamp": datetime.now().isoformat(),
                    "source": "finnhub"
                }
        except Exception as e:
            logging.warning(f"Finnhub quote fallita per {ticker}: {e}")

        return None
