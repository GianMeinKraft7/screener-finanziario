from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional, Dict, Any

class PriceProvider(ABC):
    @abstractmethod
    def fetch_daily_candles(self, tickers: list[str]) -> Dict[str, pd.DataFrame]:
        """Scarica lo storico giornaliero OHLCV per i ticker indicati."""
        pass

class QuoteProvider(ABC):
    @abstractmethod
    def fetch_quote(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Restituisce il prezzo corrente e le variazioni per il ticker."""
        pass

class FundamentalsProvider(ABC):
    @abstractmethod
    def fetch_fundamentals(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Restituisce i dati fondamentali (bilanci) per il ticker."""
        pass
