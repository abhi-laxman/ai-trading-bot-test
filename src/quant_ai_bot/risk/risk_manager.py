from datetime import UTC, datetime
from decimal import Decimal

from quant_ai_bot.config import _load_yaml_cached
from quant_ai_bot.dataclasses import PortfolioSnapshot, RiskEvaluationResult, RiskLimitsConfig
from quant_ai_bot.paths import DEFAULT_RISK_LIMITS_CONFIG_YAML
from quant_ai_bot.risk.sizing import (
    build_bracket_plan,
    calculate_position_size,
    to_decimal,
)
from quant_ai_bot.schemas import AIResearchDecision, OrderSide, TradeIntent

# @dataclass(frozen=True)
# class RiskLimitsConfig:
#     """Hard portfolio and intraday risk limits (mirrors configs/risk_limits.yaml)."""

#     max_daily_loss_dollars: Decimal = Decimal("500.00")
#     max_risk_per_trade_pct: Decimal = Decimal("1.00")
#     min_risk_per_trade_pct: Decimal = Decimal("0.10")
#     max_position_notional_pct: Decimal = Decimal("25.00")
#     max_open_positions: int = 5
#     min_conviction: float = 0.55
#     min_abs_sentiment: float = 0.15
#     max_spread_bps: Decimal = Decimal("15.0")
#     allow_fractional_shares: bool = False
#     tick_size: Decimal = Decimal("0.01")
#     kill_switch_active: bool = False


# @dataclass
# class PortfolioSnapshot:
#     account_equity: Decimal
#     realized_pnl_today: Decimal = Decimal("0.00")
#     unrealized_pnl_today: Decimal = Decimal("0.00")
#     open_positions_count: int = 0
#     open_tickers: set[str] = field(default_factory=set)


# @dataclass(frozen=True)
# class RiskEvaluationResult:
#     allowed: bool
#     reason: str
#     intent: TradeIntent | None = None
#     bracket: BracketPlan | None = None


def _bias_to_side(bias: str) -> OrderSide | None:
    if bias == "LONG":
        return "BUY"
    if bias == "SHORT":
        return "SELL"
    return None


def evaluate_trade_risk(
    *,
    decision: AIResearchDecision,
    portfolio: PortfolioSnapshot,
    entry_price: Decimal | float | str,
    atr: Decimal | float | str,
    limits: RiskLimitsConfig,
    spread_bps: Decimal | float | str = Decimal("0.0"),
    now: datetime | None = None,
) -> RiskEvaluationResult:
    """Run deterministic pre-trade checks and produce a TradeIntent if approved."""
    limits = (
        limits
        or RiskLimitsConfig(**_load_yaml_cached(DEFAULT_RISK_LIMITS_CONFIG_YAML, RiskLimitsConfig))
        or RiskLimitsConfig()
    )
    current_time = (
        now.astimezone(UTC)
        if (now and now.tzinfo)
        else (now.replace(tzinfo=UTC) if now else datetime.now(UTC))
    )

    # 1. Manual / system kill-switch
    if limits.kill_switch_active:
        return RiskEvaluationResult(False, "Kill-switch is active")

    # 2. AI approval & directional bias check
    if not decision.approved or decision.bias == "FLAT":
        return RiskEvaluationResult(False, "AI decision not approved or bias is FLAT")

    side = _bias_to_side(decision.bias)
    if side is None:
        return RiskEvaluationResult(False, f"Unsupported bias: {decision.bias}")

    # 3. Signal TTL expiration check
    if decision.is_expired(current_time):
        return RiskEvaluationResult(False, "AI research decision expired (TTL exceeded)")

    # 4. Conviction & sentiment thresholds
    if decision.conviction < limits.min_conviction:
        return RiskEvaluationResult(
            False,
            f"Conviction {decision.conviction:.2f} below minimum {limits.min_conviction:.2f}",
        )

    if abs(decision.sentiment_score) < limits.min_abs_sentiment:
        return RiskEvaluationResult(
            False,
            f"""Sentiment magnitude {abs(decision.sentiment_score):.2f} 
                        below minimum {limits.min_abs_sentiment:.2f}""",
        )

    # 5. Daily drawdown / loss limit check (realized + unrealized)
    total_daily_pnl = to_decimal(portfolio.realized_pnl_today) + to_decimal(
        portfolio.unrealized_pnl_today
    )
    max_loss_limit = abs(to_decimal(limits.max_daily_loss_dollars))
    if total_daily_pnl <= -max_loss_limit:
        return RiskEvaluationResult(
            False,
            f"Daily loss limit reached ({total_daily_pnl} <= -{max_loss_limit})",
        )

    # 6. Open position count & duplicate ticker guard
    if portfolio.open_positions_count >= limits.max_open_positions:
        return RiskEvaluationResult(
            False,
            f"""Max open positions reached :
                    ({portfolio.open_positions_count}/{limits.max_open_positions})""",
        )

    if decision.ticker in {t.strip().upper() for t in portfolio.open_tickers}:
        return RiskEvaluationResult(False, f"Position already open for {decision.ticker}")

    # 7. Bid/ask spread guardrail
    spread_dec = to_decimal(spread_bps)
    if spread_dec > to_decimal(limits.max_spread_bps):
        return RiskEvaluationResult(
            False,
            f"Spread {spread_dec} bps exceeds max {limits.max_spread_bps} bps",
        )

    # 8. Clamp AI-suggested risk_per_trade_pct inside hard bounds
    clamped_risk_pct = min(
        max(to_decimal(decision.risk_per_trade_pct), to_decimal(limits.min_risk_per_trade_pct)),
        to_decimal(limits.max_risk_per_trade_pct),
    )

    # 9. Compute ATR bracket levels & position size
    try:
        bracket = build_bracket_plan(
            side=side,
            entry_price=entry_price,
            atr=atr,
            stop_atr_mult=decision.stop_atr_mult,
            take_profit_atr_mult=decision.take_profit_atr_mult,
            tick_size=limits.tick_size,
        )
        size_plan = calculate_position_size(
            account_equity=portfolio.account_equity,
            risk_per_trade_pct=clamped_risk_pct,
            entry_price=bracket.entry_price,
            stop_loss=bracket.stop_loss,
            max_position_notional_pct=limits.max_position_notional_pct,
            allow_fractional=limits.allow_fractional_shares,
            min_quantity=Decimal("1"),
        )
    except ValueError as exc:
        return RiskEvaluationResult(False, f"Sizing/bracket error: {exc}")

    if size_plan.quantity <= Decimal("0") or size_plan.risk_dollars <= Decimal("0"):
        return RiskEvaluationResult(False, "Calculated position size is zero")

    intent = TradeIntent(
        ticker=decision.ticker,
        side=side,
        quantity=size_plan.quantity,
        entry_price=float(bracket.entry_price),
        stop_loss=bracket.stop_loss,
        take_profit=bracket.take_profit,
        risk_dollars=float(size_plan.risk_dollars),
        conviction=decision.conviction,
        trigger_reason=(
            f"AI={decision.bias} (conv={decision.conviction:.2f}), "
            f"risk={clamped_risk_pct}%, stop_atr={decision.stop_atr_mult}x, "
            f"size_cap={size_plan.limiting_factor}"
        ),
        created_at=current_time,
    )

    return RiskEvaluationResult(
        allowed=True,
        reason="Approved by deterministic risk manager",
        intent=intent,
        bracket=bracket,
    )
