from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd

from quant_ai_bot.config import _load_yaml_cached
from quant_ai_bot.dataclasses import TechnicalsConfig
from quant_ai_bot.features.intraday_technicals import _compute_trigger_indicators
from quant_ai_bot.paths import (
    DEFAULT_INTRADAY_STRATEGY_CONGIF_YAML,
    DEFAULT_RISK_LIMITS_CONFIG_YAML,
)
from quant_ai_bot.risk.risk_manager import (
    PortfolioSnapshot,
    RiskEvaluationResult,
    RiskLimitsConfig,
    evaluate_trade_risk,
)
from quant_ai_bot.schemas import AIResearchDecision

# @dataclass(frozen=True)
# class IntradayStrategyConfig:
#     atr_length: int = 14
#     fast_ema_length: int = 9
#     slow_ema_length: int = 21
#     min_rvol: float = 1.0
#     require_vwap_alignment: bool = True
#     require_ema_alignment: bool = True


# def _compute_trigger_indicators(
#     df: pd.DataFrame,
#     cfg: IntradayStrategyConfig,
# ) -> pd.DataFrame:
#     out = df.copy()
#     out["vwap"] = ta.vwap(out["high"], out["low"], out["close"], out["volume"])
#     out["atr"] = ta.atr(out["high"], out["low"], out["close"], length=cfg.atr_length)
#     out["ema_fast"] = ta.ema(out["close"], length=cfg.fast_ema_length)
#     out["ema_slow"] = ta.ema(out["close"], length=cfg.slow_ema_length)
#     vol_ma = out["volume"].rolling(20).mean()
#     out["rvol"] = out["volume"] / vol_ma.replace(0, pd.NA)
#     return out


def evaluate_hybrid_signal(
    *,
    decision: AIResearchDecision,
    bars_df: pd.DataFrame,
    portfolio: PortfolioSnapshot,
    strategy_cfg: TechnicalsConfig,  # IntradayStrategyConfig = IntradayStrategyConfig(),
    risk_limits: RiskLimitsConfig,
    spread_bps: Decimal | float | str = Decimal("0.0"),
    now: datetime | None = None,
) -> RiskEvaluationResult:
    """Gate AI directional bias on deterministic technical triggers, then apply risk sizing."""
    risk_limits = (
        risk_limits
        or RiskLimitsConfig(**_load_yaml_cached(DEFAULT_RISK_LIMITS_CONFIG_YAML, RiskLimitsConfig))
        or RiskLimitsConfig()
    )
    strategy_cfg = (
        strategy_cfg
        or TechnicalsConfig(
            **_load_yaml_cached(DEFAULT_INTRADAY_STRATEGY_CONGIF_YAML, TechnicalsConfig)
        )
        or TechnicalsConfig()
    )
    current_time = (
        now.astimezone(UTC)
        if (now and now.tzinfo)
        else (now.replace(tzinfo=UTC) if now else datetime.now(UTC))
    )

    if not decision.approved or decision.bias == "FLAT":
        return RiskEvaluationResult(False, "AI decision is FLAT or unapproved")

    if decision.is_expired(current_time):
        return RiskEvaluationResult(False, "AI decision expired before technical trigger")

    min_bars = max(strategy_cfg.atr_length, strategy_cfg.slow_ema_length, 20) + 2
    if bars_df.empty or len(bars_df) < min_bars:
        return RiskEvaluationResult(False, f"Insufficient bars ({len(bars_df)} < {min_bars})")

    ind = _compute_trigger_indicators(bars_df, strategy_cfg)
    last = ind.iloc[-1]

    if any(pd.isna(last[col]) for col in ("close", "vwap", "atr", "ema_fast", "ema_slow")):
        return RiskEvaluationResult(False, "Indicator warmup incomplete (NaN values present)")

    close = float(last["close"])
    vwap = float(last["vwap"])
    atr = float(last["atr"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])
    rvol = float(last["rvol"]) if pd.notna(last["rvol"]) else 1.0

    if atr <= 0.0 or close <= 0.0:
        return RiskEvaluationResult(False, "Non-positive close or ATR")

    if rvol < strategy_cfg.min_rvol:
        return RiskEvaluationResult(
            False,
            f"Relative volume {rvol:.2f}x below threshold {strategy_cfg.min_rvol:.2f}x",
        )

    # Deterministic directional trigger alignment
    if decision.bias == "LONG":
        if strategy_cfg.require_vwap_alignment and close <= vwap:
            return RiskEvaluationResult(
                False, f"LONG blocked: close ({close:.2f}) <= VWAP ({vwap:.2f})"
            )
        if strategy_cfg.require_ema_alignment and ema_fast <= ema_slow:
            return RiskEvaluationResult(
                False,
                f"LONG blocked: fast EMA ({ema_fast:.2f}) <= slow EMA ({ema_slow:.2f})",
            )
    elif decision.bias == "SHORT":
        if strategy_cfg.require_vwap_alignment and close >= vwap:
            return RiskEvaluationResult(
                False, f"SHORT blocked: close ({close:.2f}) >= VWAP ({vwap:.2f})"
            )
        if strategy_cfg.require_ema_alignment and ema_fast >= ema_slow:
            return RiskEvaluationResult(
                False,
                f"SHORT blocked: fast EMA ({ema_fast:.2f}) >= slow EMA ({ema_slow:.2f})",
            )

    # Hand off to deterministic Decimal risk & sizing firewall
    return evaluate_trade_risk(
        decision=decision,
        portfolio=portfolio,
        entry_price=Decimal(str(round(close, 4))),
        atr=Decimal(str(round(atr, 4))),
        limits=risk_limits,
        spread_bps=spread_bps,
        now=current_time,
    )
