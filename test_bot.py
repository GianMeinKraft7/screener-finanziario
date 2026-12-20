#!/usr/bin/env python3
import os, json, requests
BOT = "8984301610:AAHaeMO03ayS52p_It0M9Z-mciblcccWL5o"  # il tuo token
CHAT_ID = int(input("Inserisci TELEGRAM_CHAT_ID: ").strip())
msg = """📢 TEST SCREENER - NOTIFICA FUNZIONA!

Se leggi questo messaggio, il canale Telegram è operativo.
Il bot proverà a mandarti i segnali di acquisto/vendita ogni ora."""
r = requests.post(f"https://api.telegram.org/bot{BOT}/sendMessage", json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=15)
if r.ok:
    print("✅ TEST RIEUSTO: il bot ha inviato il messaggio di prova al tuo chat ID")
else:
    print("❌ ERRORE:", r.text)