import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from quant_ai_bot.paths import DEFAULT_CONTROL_STATE_PATH

# from dotenv import load_dotenv
# load_dotenv()

logger = logging.getLogger("quant_ai_bot.telegram")

# DEFAULT_CONTROL_STATE_PATH = Path("data/raw/runtime_control.json")


@dataclass
class RemoteControlState:
    orders_halted: bool = False
    halted_reason: str = ""
    updated_at_utc: str = ""


def load_control_state(path: Path = DEFAULT_CONTROL_STATE_PATH) -> RemoteControlState:
    if not path.exists():
        return RemoteControlState()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return RemoteControlState(
            orders_halted=bool(data.get("orders_halted", False)),
            halted_reason=str(data.get("halted_reason", "")),
            updated_at_utc=str(data.get("updated_at_utc", "")),
        )
    except Exception:
        return RemoteControlState()


def save_control_state(state: RemoteControlState, path: Path = DEFAULT_CONTROL_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "orders_halted": state.orders_halted,
                "halted_reason": state.halted_reason,
                "updated_at_utc": state.updated_at_utc,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class TelegramController:
    """Sends status & order alerts and listens for /stop, /pause, /resume, and /status."""

    def __init__(
        self,
        *,
        bot_token: str | None = None,
        chat_id: str | None = None,
        state_path: Path = DEFAULT_CONTROL_STATE_PATH,
        status_provider: Callable[[], str] | None = None,
        on_halt: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
    ) -> None:

        self.bot_token = (bot_token or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
        self.chat_id = str(chat_id or os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
        self.state_path = state_path
        self.status_provider = status_provider
        self.on_halt = on_halt
        self.on_resume = on_resume

        self.enabled = bool(self.bot_token and self.chat_id)
        self._lock = threading.Lock()
        self._state = load_control_state(self.state_path)
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._last_update_id: int | None = None

    @property
    def orders_halted(self) -> bool:
        with self._lock:
            return self._state.orders_halted

    def halt_orders(self, reason: str = "Stopped from phone via Telegram") -> None:
        from datetime import UTC, datetime

        with self._lock:
            self._state = RemoteControlState(
                orders_halted=True,
                halted_reason=reason,
                updated_at_utc=datetime.now(UTC).isoformat(),
            )
            save_control_state(self._state, self.state_path)

        if self.on_halt is not None:
            try:
                self.on_halt()
            except Exception as exc:
                logger.warning("on_halt callback error: %s", exc)

    def resume_orders(self, reason: str = "Resumed from phone via Telegram") -> None:
        from datetime import UTC, datetime

        with self._lock:
            self._state = RemoteControlState(
                orders_halted=False,
                halted_reason=reason,
                updated_at_utc=datetime.now(UTC).isoformat(),
            )
            save_control_state(self._state, self.state_path)

        if self.on_resume is not None:
            try:
                self.on_resume()
            except Exception as exc:
                logger.warning("on_resume callback error: %s", exc)

    def _api_request(
        self, method: str, params: dict | None = None, timeout: int = 15
    ) -> dict | None:
        if not self.bot_token:
            return None
        url = f"https://api.telegram.org/bot{self.bot_token}/{method}"
        payload = urlencode(params or {}).encode("utf-8")
        req = Request(url, data=payload, method="POST")
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (URLError, TimeoutError, ValueError) as exc:
            logger.debug("Telegram API %s error: %s", method, exc)
            return None

    def send_message(self, text: str) -> None:
        if not self.enabled:
            return
        self._api_request(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": text,
                "disable_web_page_preview": "true",
            },
        )

    def send_status(self, extra_summary: str | None = None) -> None:
        halted = self.orders_halted
        state_label = (
            "HALTED (orders blocked until /resume)" if halted else "ACTIVE (trading enabled)"
        )
        lines = [f"Bot State: {state_label}"]
        if halted and self._state.halted_reason:
            lines.append(f"Halt Reason: {self._state.halted_reason}")
        if extra_summary:
            lines.append(extra_summary)
        elif self.status_provider is not None:
            lines.append(self.status_provider())
        self.send_message("\n".join(lines))

    def send_order_alert(
        self,
        *,
        ticker: str,
        side: str,
        quantity: Decimal | int | float | str,
        order_id: str,
        status: str,
        entry_price: Decimal | float | str | None = None,
        stop_loss: Decimal | float | str | None = None,
        take_profit: Decimal | float | str | None = None,
        paper: bool = True,
        note: str = "",
    ) -> None:
        env = "PAPER" if paper else "LIVE"
        lines = [
            f"[{env}] Order {status}: {side} {quantity} {ticker}",
            f"Order ID: {order_id}",
        ]
        if entry_price is not None:
            lines.append(f"Entry: ${entry_price}")
        if stop_loss is not None:
            lines.append(f"Stop-Loss: ${stop_loss}")
        if take_profit is not None:
            lines.append(f"Take-Profit: ${take_profit}")
        if note:
            lines.append(f"Note: {note}")
        self.send_message("\n".join(lines))

    def _handle_command(self, text: str) -> None:
        cmd = text.strip().split()[0].lower() if text.strip() else ""
        # Strip @botname suffix if present (e.g. /stop@my_bot)
        cmd = cmd.split("@")[0]

        if cmd in ("/stop", "/pause", "/halt"):
            self.halt_orders("Paused via Telegram command")
            self.send_message(
                "All new order filling is now STOPPED. Send /resume when ready to continue."
            )
        elif cmd in ("/resume", "/start"):
            self.resume_orders("Resumed via Telegram command")
            self.send_message("Order filling is now RESUMED.")
        elif cmd == "/status":
            self.send_status()
        elif cmd == "/help":
            self.send_message(
                "Commands:\n"
                "/status - Show bot & portfolio status\n"
                "/stop - Stop all order filling until /resume\n"
                "/resume - Resume order filling"
            )

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            params: dict[str, str | int] = {"timeout": 20}
            if self._last_update_id is not None:
                params["offset"] = self._last_update_id + 1

            data = self._api_request("getUpdates", params=params, timeout=25)
            if not data or not data.get("ok"):
                self._stop_event.wait(3.0)
                continue

            for upd in data.get("result", []):
                update_id = upd.get("update_id")
                if isinstance(update_id, int):
                    self._last_update_id = update_id

                msg = upd.get("message") or upd.get("edited_message") or {}
                sender_chat_id = str((msg.get("chat") or {}).get("id") or "")
                text = msg.get("text") or ""

                # Ignore messages from any chat other than TELEGRAM_CHAT_ID
                if sender_chat_id != self.chat_id:
                    continue

                if text.startswith("/"):
                    self._handle_command(text)

            time.sleep(0.2)

    def start_polling(self) -> None:
        if not self.enabled:
            logger.info(
                "Telegram controller disabled (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set)."
            )
            return
        if self._poll_thread and self._poll_thread.is_alive():
            return
        self._stop_event.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop, name="telegram-poll", daemon=True
        )
        self._poll_thread.start()
        logger.info(
            "Telegram polling started for chat_id=%s (halted=%s)", self.chat_id, self.orders_halted
        )

    def stop_polling(self) -> None:
        self._stop_event.set()
        if self._poll_thread and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=2.0)
