import sqlite3
import os
import logging
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screener_cache.db")

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Inizializza tutte le tabelle SQLite necessarie per il caching."""
    conn = get_connection()
    cursor = conn.cursor()

    # Tabella Candele Giornaliere (EOD)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candles (
            ticker TEXT,
            date TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            source TEXT,
            updated_at TEXT,
            PRIMARY KEY (ticker, date)
        )
    """)

    # Tabella Quote Orarie / Correnti (da Finnhub o fallback)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS quotes (
            ticker TEXT PRIMARY KEY,
            price REAL,
            change REAL,
            change_pct REAL,
            high REAL,
            low REAL,
            open REAL,
            prev_close REAL,
            timestamp TEXT,
            source TEXT
        )
    """)

    # Tabella Fondamentali (SEC EDGAR)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fundamentals (
            ticker TEXT,
            cik TEXT,
            revenues REAL,
            net_income REAL,
            total_assets REAL,
            free_cash_flow REAL,
            total_debt REAL,
            fiscal_year TEXT,
            fiscal_period TEXT,
            updated_at TEXT,
            PRIMARY KEY (ticker, fiscal_year, fiscal_period)
        )
    """)

    # Tabella Contatore API Usage (es. Twelve Data max 800/giorno)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS api_usage (
            provider TEXT,
            date TEXT,
            request_count INTEGER,
            PRIMARY KEY (provider, date)
        )
    """)

    conn.commit()
    conn.close()
    logging.info("Database SQLite inizializzato correttamente.")

def get_api_usage(provider: str, date_str: str) -> int:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT request_count FROM api_usage WHERE provider = ? AND date = ?", (provider, date_str))
    row = cursor.fetchone()
    conn.close()
    return row["request_count"] if row else 0

def increment_api_usage(provider: str, date_str: str, count: int = 1):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO api_usage (provider, date, request_count) VALUES (?, ?, ?)
        ON CONFLICT(provider, date) DO UPDATE SET request_count = request_count + ?
    """, (provider, date_str, count, count))
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
