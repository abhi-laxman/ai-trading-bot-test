import os
import uuid
from dataclasses import dataclass
from decimal import Decimal

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import (
    MarketOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from quant_ai_bot.dataclasses import PortfolioSnapshot
from quant_ai_bot.risk.sizing import to_decimal
from quant_ai_bot.schemas import TradeIntent

# from dotenv import load_dotenv

# load_dotenv()


@dataclass(frozen=True)
class OrderExecutionReceipt:
    submitted: bool
    order_id: str
    client_order_id: str
    ticker: str
    side: str
    quantity: Decimal
    status: str
    paper: bool
    raw_message: str = ""


class AlpacaBrokerClient:
    """Paper-first Alpaca execution client with bracket order support."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        secret_key: str | None = None,
        paper: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.paper = paper
        self.dry_run = dry_run
        self._client: TradingClient | None = None

        if not self.dry_run:
            key = api_key or os.environ.get("APCA_API_KEY_ID")
            secret = secret_key or os.environ.get("APCA_API_SECRET_KEY")
            if not key or not secret:
                raise OSError("Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY")
            self._client = TradingClient(key, secret, paper=self.paper)

    def fetch_portfolio_snapshot(self) -> PortfolioSnapshot:
        """Read live/paper account equity, daily P&L, and open positions using Decimal."""
        if self.dry_run or self._client is None:
            return PortfolioSnapshot(
                account_equity=Decimal("100000.00"),
                realized_pnl_today=Decimal("0.00"),
                unrealized_pnl_today=Decimal("0.00"),
                open_positions_count=0,
                open_tickers=set(),
            )

        account = self._client.get_account()
        positions = self._client.get_all_positions()

        equity = to_decimal(account.equity)
        last_equity = to_decimal(account.last_equity)
        daily_pnl = equity - last_equity
        open_tickers = {
            str(p.symbol).strip().upper() for p in positions if getattr(p, "symbol", None)
        }

        return PortfolioSnapshot(
            account_equity=equity,
            realized_pnl_today=daily_pnl,
            unrealized_pnl_today=Decimal("0.00"),
            open_positions_count=len(open_tickers),
            open_tickers=open_tickers,
        )

    def submit_trade_intent(self, intent: TradeIntent) -> OrderExecutionReceipt:
        """Submit a TradeIntent as an exchange-side bracket order when stop & TP are set."""
        client_order_id = f"qai-{intent.ticker.lower()}-{uuid.uuid4().hex[:12]}"
        qty_dec = to_decimal(intent.quantity)

        if self.dry_run or self._client is None:
            return OrderExecutionReceipt(
                submitted=True,
                order_id=f"dry-{uuid.uuid4().hex[:10]}",
                client_order_id=client_order_id,
                ticker=intent.ticker,
                side=intent.side,
                quantity=qty_dec,
                status="DRY_RUN_SIMULATED",
                paper=True,
                raw_message=f"Simulated {intent.side} {qty_dec} {intent.ticker}",
            )

        alpaca_side = OrderSide.BUY if intent.side == "BUY" else OrderSide.SELL

        if intent.stop_loss is not None and intent.take_profit is not None:
            if qty_dec != qty_dec.to_integral_value():
                raise ValueError("Alpaca bracket orders require whole-number share quantities")

            sl_dec = to_decimal(intent.stop_loss)
            tp_dec = to_decimal(intent.take_profit)

            req = MarketOrderRequest(
                symbol=intent.ticker,
                qty=int(qty_dec),
                side=alpaca_side,
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                client_order_id=client_order_id,
                take_profit=TakeProfitRequest(limit_price=float(tp_dec)),
                stop_loss=StopLossRequest(stop_price=float(sl_dec)),
            )
        else:
            req = MarketOrderRequest(
                symbol=intent.ticker,
                qty=float(qty_dec),
                side=alpaca_side,
                time_in_force=TimeInForce.DAY,
                client_order_id=client_order_id,
            )

        order = self._client.submit_order(order_data=req)
        return OrderExecutionReceipt(
            submitted=True,
            order_id=str(order.id),
            client_order_id=str(order.client_order_id),
            ticker=intent.ticker,
            side=intent.side,
            quantity=qty_dec,
            status=str(order.status),
            paper=self.paper,
            raw_message="Submitted to Alpaca",
        )

    def emergency_close_all(self, cancel_orders: bool = True) -> None:
        """Kill-switch helper: cancel open orders and flatten all positions."""
        if self.dry_run or self._client is None:
            return
        self._client.close_all_positions(cancel_orders=cancel_orders)
