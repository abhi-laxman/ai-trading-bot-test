from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from quant_ai_bot.dataclasses import BracketPlan, PositionSizePlan

CENT = Decimal("0.01")
WHOLE_UNIT = Decimal("1")


# @dataclass(frozen=True)
# class BracketPlan:
#     entry_price: Decimal
#     stop_loss: Decimal
#     take_profit: Decimal | None
#     stop_distance_per_unit: Decimal


# @dataclass(frozen=True)
# class PositionSizePlan:
#     quantity: Decimal
#     risk_dollars: Decimal
#     notional_dollars: Decimal
#     limiting_factor: str


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    """Safely convert numeric inputs to Decimal without binary-float artifacts."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(str(value))
    return Decimal(str(value).strip())


def round_price(price: Decimal, tick_size: Decimal = CENT) -> Decimal:
    if tick_size <= Decimal("0"):
        raise ValueError("tick_size must be positive")
    return (price / tick_size).quantize(WHOLE_UNIT, rounding=ROUND_HALF_UP) * tick_size


def build_bracket_plan(
    *,
    side: str,
    entry_price: Decimal | float | str,
    atr: Decimal | float | str,
    stop_atr_mult: Decimal | float | str = Decimal("1.5"),
    take_profit_atr_mult: Decimal | float | str | None = Decimal("3.0"),
    tick_size: Decimal = CENT,
) -> BracketPlan:
    """Compute entry, stop-loss, and optional take-profit levels using ATR."""
    side_norm = side.strip().upper()
    if side_norm not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported order side: {side}")

    entry = round_price(to_decimal(entry_price), tick_size)
    atr_dec = to_decimal(atr)
    stop_mult = to_decimal(stop_atr_mult)

    if entry <= Decimal("0"):
        raise ValueError("entry_price must be positive")
    if atr_dec <= Decimal("0"):
        raise ValueError("atr must be positive")
    if stop_mult <= Decimal("0"):
        raise ValueError("stop_atr_mult must be positive")

    raw_stop_dist = atr_dec * stop_mult

    if side_norm == "BUY":
        stop_loss = round_price(entry - raw_stop_dist, tick_size)
        if stop_loss <= Decimal("0") or stop_loss >= entry:
            raise ValueError("Invalid BUY stop_loss computed from entry and ATR")
        stop_dist = entry - stop_loss

        take_profit: Decimal | None = None
        if take_profit_atr_mult is not None:
            tp_mult = to_decimal(take_profit_atr_mult)
            if tp_mult > Decimal("0"):
                tp_candidate = round_price(entry + (atr_dec * tp_mult), tick_size)
                if tp_candidate > entry:
                    take_profit = tp_candidate
    else:  # SELL
        stop_loss = round_price(entry + raw_stop_dist, tick_size)
        if stop_loss <= entry:
            raise ValueError("Invalid SELL stop_loss computed from entry and ATR")
        stop_dist = stop_loss - entry

        take_profit = None
        if take_profit_atr_mult is not None:
            tp_mult = to_decimal(take_profit_atr_mult)
            if tp_mult > Decimal("0"):
                tp_candidate = round_price(entry - (atr_dec * tp_mult), tick_size)
                if Decimal("0") < tp_candidate < entry:
                    take_profit = tp_candidate

    return BracketPlan(
        entry_price=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        stop_distance_per_unit=stop_dist,
    )


def calculate_position_size(
    *,
    account_equity: Decimal | float | str,
    risk_per_trade_pct: Decimal | float | str,
    entry_price: Decimal | float | str,
    stop_loss: Decimal | float | str,
    max_position_notional_pct: Decimal | float | str = Decimal("25.0"),
    allow_fractional: bool = False,
    min_quantity: Decimal = Decimal("1"),
) -> PositionSizePlan:
    """Calculate exact position quantity bounded by equity risk % and max notional %."""
    equity = to_decimal(account_equity)
    risk_pct = to_decimal(risk_per_trade_pct)
    entry = to_decimal(entry_price)
    stop = to_decimal(stop_loss)
    max_notional_pct = to_decimal(max_position_notional_pct)

    if equity <= Decimal("0"):
        raise ValueError("account_equity must be positive")
    if entry <= Decimal("0") or stop <= Decimal("0"):
        raise ValueError("entry_price and stop_loss must be positive")
    if risk_pct <= Decimal("0"):
        raise ValueError("risk_per_trade_pct must be positive")

    stop_distance = abs(entry - stop)
    if stop_distance <= Decimal("0"):
        raise ValueError("stop_distance cannot be zero")

    max_risk_dollars = equity * (risk_pct / Decimal("100"))
    max_notional_dollars = equity * (max_notional_pct / Decimal("100"))

    qty_by_risk = max_risk_dollars / stop_distance
    qty_by_notional = max_notional_dollars / entry

    if qty_by_risk <= qty_by_notional:
        raw_qty = qty_by_risk
        limiting = "risk_per_trade_pct"
    else:
        raw_qty = qty_by_notional
        limiting = "max_position_notional_pct"

    step = Decimal("0.01") if allow_fractional else WHOLE_UNIT
    qty = (raw_qty / step).quantize(WHOLE_UNIT, rounding=ROUND_DOWN) * step

    if qty < to_decimal(min_quantity):
        qty = Decimal("0")

    actual_risk_dollars = (qty * stop_distance).quantize(CENT, rounding=ROUND_HALF_UP)
    actual_notional = (qty * entry).quantize(CENT, rounding=ROUND_HALF_UP)

    return PositionSizePlan(
        quantity=qty,
        risk_dollars=actual_risk_dollars,
        notional_dollars=actual_notional,
        limiting_factor=limiting,
    )
