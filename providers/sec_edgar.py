import requests
import logging
from typing import Optional, Dict, Any
from datetime import datetime
from providers.base import FundamentalsProvider
from providers.rate_limiter import rate_limited, retry_with_backoff

class SecEdgarFundamentalsProvider(FundamentalsProvider):
    def __init__(self, user_agent: str):
        self.user_agent = user_agent
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self._cik_map = None

    @rate_limited(max_calls_per_min=100) # Limite SEC: max 10 req/sec
    @retry_with_backoff(retries=3, backoff_in_seconds=1)
    def _load_cik_map(self) -> dict[str, str]:
        if self._cik_map is not None:
            return self._cik_map

        url = "https://www.sec.gov/files/company_tickers.json"
        response = requests.get(url, headers=self.headers, timeout=15)
        response.raise_for_status()
        data = response.json()

        cik_map = {}
        for entry in data.values():
            ticker = entry["ticker"].upper()
            cik = str(entry["cik_str"]).zfill(10)
            cik_map[ticker] = cik

        self._cik_map = cik_map
        return cik_map

    @rate_limited(max_calls_per_min=100)
    @retry_with_backoff(retries=3, backoff_in_seconds=1)
    def fetch_fundamentals(self, ticker: str) -> Optional[Dict[str, Any]]:
        try:
            cik_map = self._load_cik_map()
            cik = cik_map.get(ticker.upper())
            if not cik:
                return None

            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            data = response.json()

            facts = data.get("facts", {}).get("us-gaap", {})

            # Estrazione normalizzata di ricavi e utile netto (us-gaap tags comuni)
            revenues = self._extract_latest_fact(facts, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"])
            net_income = self._extract_latest_fact(facts, ["NetIncomeLoss", "ProfitLoss"])

            return {
                "ticker": ticker,
                "cik": cik,
                "revenues": revenues,
                "net_income": net_income,
                "total_assets": None,
                "free_cash_flow": None,
                "total_debt": None,
                "fiscal_year": datetime.now().strftime("%Y"),
                "fiscal_period": "FY",
                "updated_at": datetime.now().isoformat()
            }
        except Exception as e:
            logging.warning(f"SEC EDGAR fallita per {ticker}: {e}")
            return None

    def _extract_latest_fact(self, us_gaap: dict, tag_candidates: list[str]) -> Optional[float]:
        for tag in tag_candidates:
            if tag in us_gaap:
                units = us_gaap[tag].get("units", {})
                for unit_key in ["USD", "pure"]:
                    if unit_key in units:
                        items = units[unit_key]
                        # Filtra per formati annuali (FY)
                        fy_items = [i for i in items if i.get("form") in ["10-K", "10-Q"] and i.get("val") is not None]
                        if fy_items:
                            fy_items.sort(key=lambda x: x.get("end", ""), reverse=True)
                            return float(fy_items[0]["val"])
        return None
