"""
Remote kill switch: stop your scripts from Telegram.

Needs telegram_bot.py in the same folder (and env vars
TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID).

1) In each script you want to control, add at the top:
       from telegram_stopper import register_self
       register_self()          # name defaults to the file name, e.g. main.py -> "main"

2) Run the controller (keep it running in the background):
       python telegram_stopper.py

3) From your phone, message the bot:
       /stop main     stop only main.py
       /stop          stop ALL registered scripts
       /status        list registered scripts
"""

import atexit
import os
import signal
import sys
import time
from pathlib import Path

import requests

from quant_ai_bot.execution.telegram import telegram_bot as tb

PID_DIR = Path.home() / ".script_pids"


# ---------- Called by the scripts you want to be able to stop ----------
def register_self(name: str | None = None) -> None:
    """Record this process (PID + name) so the controller can stop it."""
    name = name or Path(sys.argv[0]).stem or "script"
    PID_DIR.mkdir(exist_ok=True)
    pid_file = PID_DIR / f"{os.getpid()}.pid"
    pid_file.write_text(name)
    atexit.register(lambda: pid_file.unlink(missing_ok=True))


# ---------- Controller side ----------
def _registered() -> list[tuple[int, str]]:
    if not PID_DIR.exists():
        return []
    items = []
    for f in PID_DIR.glob("*.pid"):
        if f.stem.isdigit() and int(f.stem) != os.getpid():
            items.append((int(f.stem), f.read_text().strip()))
    return items


def stop(target: str | None = None) -> str:
    """Stop scripts named `target` (or all if target is None)."""
    target = target.lower().removesuffix(".py") if target else None
    stopped, failed = [], []
    for pid, name in _registered():
        if target and name.lower() != target:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            stopped.append(f"{name} ({pid})")
        except ProcessLookupError:
            pass  # already gone (stale file)
        except PermissionError:
            failed.append(f"{name} ({pid})")
        (PID_DIR / f"{pid}.pid").unlink(missing_ok=True)
    if not stopped and not failed:
        return f"No running script named '{target}'." if target else "No running scripts found."
    msg = f"Stopped: {', '.join(stopped)}" if stopped else ""
    if failed:
        msg += f"\nPermission denied: {', '.join(failed)}"
    return msg.strip()


def status() -> str:
    items = _registered()
    return (
        "Registered: " + ", ".join(f"{n} ({p})" for p, n in items)
        if items
        else "No registered scripts."
    )


def handle(text: str) -> str:
    parts = text.strip().split()
    cmd = parts[0].lower().lstrip("/") if parts else ""
    if cmd == "stop":
        return stop(parts[1] if len(parts) > 1 else None)
    if cmd == "status":
        return status()
    return "Commands: /stop <name>, /stop (all), /status"


def run_controller() -> None:
    api = tb.API
    allowed_chat = str(tb.CHAT_ID)
    offset = None

    # Skip anything sent while the controller was offline (e.g. an old /stop)
    r = requests.get(f"{api}/getUpdates", params={"offset": -1}, timeout=15).json()
    if r.get("result"):
        offset = r["result"][-1]["update_id"] + 1

    tb.send_message("Controller online. Send /stop main to stop main.py, or /stop for all.")
    print("Controller running... (Ctrl+C to quit)")

    while True:
        try:
            r = requests.get(
                f"{api}/getUpdates",
                params={"timeout": 30, "offset": offset},
                timeout=40,
            )
            r.raise_for_status()
            for update in r.json().get("result", []):
                offset = update["update_id"] + 1
                msg = update.get("message")
                if not msg or "text" not in msg:
                    continue
                if str(msg["chat"]["id"]) != allowed_chat:  # only obey you
                    print("Ignored unauthorized chat", msg["chat"]["id"])
                    continue
                print("Received:", msg["text"])
                tb.send_message(handle(msg["text"]))
        except requests.exceptions.RequestException as e:
            print("Network error, retrying:", e)
            time.sleep(5)
        except KeyboardInterrupt:
            print("\nController stopped.")
            break


if __name__ == "__main__":
    if not tb.TOKEN or not tb.CHAT_ID:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID first.")
    run_controller()
