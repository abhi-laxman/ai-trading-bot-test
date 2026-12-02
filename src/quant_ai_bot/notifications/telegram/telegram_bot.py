"""
Telegram bot helper using the plain Bot API (only needs `requests`).

Setup:
  pip install requests
  export TELEGRAM_BOT_TOKEN="123456:ABC..."   # from @BotFather
  export TELEGRAM_CHAT_ID="123456789"         # your chat id (see `python telegram_bot.py chatid`)

Usage:
  python telegram_bot.py chatid              # print chat IDs of people who messaged the bot
  python telegram_bot.py send "Hello phone"  # use case 1: script -> Telegram
  python telegram_bot.py listen              # use case 2: Telegram -> script (prints messages)
"""

import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv(".env.test")

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
API = f"https://api.telegram.org/bot{TOKEN}"


# ---------- Use case 1: send a message from the script to Telegram ----------
def send_message(text: str, chat_id: str = CHAT_ID) -> None:
    r = requests.post(
        f"{API}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=15,
    )
    r.raise_for_status()
    print("Sent:", text)


# ---------- Use case 2: read messages received by the bot ----------
def listen() -> None:
    """Long-poll Telegram and print every incoming text message."""
    offset = None  # tells Telegram which updates we've already handled
    print("Listening for messages... (Ctrl+C to stop)")
    while True:
        try:
            r = requests.get(
                f"{API}/getUpdates",
                params={"timeout": 30, "offset": offset},
                timeout=40,
            )
            r.raise_for_status()
            for update in r.json().get("result", []):
                offset = update["update_id"] + 1
                msg = update.get("message")
                if msg and "text" in msg:
                    sender = msg["from"].get("first_name", "unknown")
                    print(f"[{sender} | chat {msg['chat']['id']}] {msg['text']}")
        except requests.exceptions.RequestException as e:
            print("Network error, retrying:", e)
        except KeyboardInterrupt:
            print("\nStopped.")
            break


# ---------- Helper: find your chat id ----------
def show_chat_ids() -> None:
    r = requests.get(f"{API}/getUpdates", timeout=15)
    r.raise_for_status()
    seen = {}
    for u in r.json().get("result", []):
        m = u.get("message")
        if m:
            seen[m["chat"]["id"]] = m["from"].get("first_name", "")
    if not seen:
        print("No messages yet. Send any message to your bot in Telegram first.")
    for cid, name in seen.items():
        print(f"chat_id={cid}  ({name})")


if __name__ == "__main__":
    if not TOKEN:
        sys.exit("Set TELEGRAM_BOT_TOKEN first.")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "send" and len(sys.argv) > 2:
        send_message(" ".join(sys.argv[2:]))
    elif cmd == "listen":
        listen()
    elif cmd == "chatid":
        show_chat_ids()
    else:
        print(__doc__)
