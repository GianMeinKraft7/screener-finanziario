# Financial Screener Automatizzato a Costo Zero

Screener finanziario automatizzato basato su **GitHub Actions**, **yfinance**, **pandas/numpy**, **Groq API (IA)** e **Telegram Bot**.

## 🚀 Caratteristiche Principali

- **Monitoraggio Portafoglio (Portafoglio):** Rileva segnali di VENDITA (profit taking / uscita) sui titoli posseduti.
- **Monitoraggio Watchlist (Watchlist):** Rileva segnali di ACQUISTO (ingresso Long) su una selezione di fino a 200 titoli (USA e Borsa Italiana `.MI`).
- **Filtro Livello 1 (Matematico):**
  - EMA 50 ed EMA 200 (Trend)
  - RSI (14) con Ipercomprato (>70), Ipervenduto (<30) e Divergenza Ribassista
  - Bande di Bollinger (20, 2)
  - MACD (12, 26, 9) con rilevamento Crossover Bullish/Bearish
  - ADX (14) per la forza del trend (>20)
  - ATR (14) con calcolo Stop-Loss dinamico (`Prezzo - 2 * ATR`)
  - Supporti e Resistenze statici a 30 giorni
- **Filtro Livello 2 (IA via Groq API):**
  - Modello `openai/gpt-oss-120b` (fallback automatico su `llama-3.3-70b-versatile`)
  - Validazione JSON dei segnali con `confirmed == True` e `confidence >= 65`
  - Spiegazione sintetica in italiano (< 25 parole)
- **Notifiche Telegram:** Invio di alert formattati in HTML tramite API Bot `sendMessage`.
- **Automazione a costo zero:** Esecuzione oraria programmata via GitHub Actions durante l'apertura dei mercati (Lun-Ven, 08:00-21:00 UTC) oltre all'avvio manuale via `workflow_dispatch`.

---

## ⚙️ Configurazione GitHub Secrets

Per attivare l'invio delle notifiche e l'analisi IA su GitHub Actions, configura i seguenti Secrets nel tuo repository GitHub (**Settings > Secrets and variables > Actions > New repository secret**):

1. `GROQ_API_KEY`: La tua API Key di Groq (ottienila gratuitamente su [console.groq.com](https://console.groq.com/)).
2. `TELEGRAM_BOT_TOKEN`: Token del tuo Bot Telegram (creato tramite [@BotFather](https://t.me/BotFather)).
3. `TELEGRAM_CHAT_ID`: ID della tua chat o canale Telegram (ottienilo tramite [@userinfobot](https://t.me/userinfobot)).

---

## 📁 Struttura del Progetto

```
screener_finanziario/
├── .env.example                 # Template per le variabili d'ambiente
├── .github/
│   └── workflows/
│       └── screener.yml         # Workflow GitHub Actions (Schedule + Dispatch)
├── config.json                  # Ticker in portafoglio e watchlist
├── requirements.txt             # Dipendenze Python
├── screener.py                  # Script di screening ed analisi
└── README.md                    # Documentazione del progetto
```
