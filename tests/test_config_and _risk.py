import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from quant_ai_bot.config import _load_yaml_cached
from quant_ai_bot.dataclasses import PortfolioSnapshot, RiskLimitsConfig, TechnicalsConfig
from quant_ai_bot.risk.risk_manager import evaluate_trade_risk
from quant_ai_bot.risk.sizing import build_bracket_plan, calculate_position_size
from quant_ai_bot.schemas import AIResearchDecision

# ---------------------------------------------------------------------------
# _load_yaml_cached tests
# ---------------------------------------------------------------------------


def test_load_yaml_cached_maps_fields_and_coerces_types(tmp_path: Path):
    cfg_file = tmp_path / "strategy.yaml"
    cfg_file.write_text(
        """
technicals:
  atr_length: "14"
  high_vol_atr_pct: "1.75"
  high_vol_rvol: 3.0
  extra_ignored_key: "should_not_appear"
top_level_extra: 123
""",
        encoding="utf-8",
    )

    result = TechnicalsConfig(**_load_yaml_cached(cfg_file, TechnicalsConfig))

    assert result == TechnicalsConfig(
        **{
            "atr_length": 14,
            "high_vol_atr_pct": Decimal("1.75"),
            "high_vol_rvol": Decimal("3.0"),
        }
    )
    assert isinstance(result.atr_length, int)
    assert isinstance(result.high_vol_atr_pct, Decimal)
    assert isinstance(result.high_vol_rvol, Decimal)
    assert "extra_ignored_key" not in result
    assert "top_level_extra" not in result


def test_load_yaml_cached_invalidates_on_mtime_change(tmp_path: Path):
    cfg_file = tmp_path / "risk.yaml"
    cfg_file.write_text('max_daily_loss_dollars: "500.00"\n', encoding="utf-8")

    first = RiskLimitsConfig(**_load_yaml_cached(cfg_file, RiskLimitsConfig))
    assert first.max_daily_loss_dollars == Decimal("500.00")

    # Mutate file and advance mtime explicitly so fast filesystems always detect change
    cfg_file.write_text('max_daily_loss_dollars: "1250.50"\n', encoding="utf-8")
    new_mtime = cfg_file.stat().st_mtime + 2.0
    os.utime(cfg_file, (new_mtime, new_mtime))

    second = RiskLimitsConfig(**_load_yaml_cached(cfg_file, RiskLimitsConfig))
    assert second.max_daily_loss_dollars == Decimal("1250.50")


def test_load_yaml_cached_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        RiskLimitsConfig(**_load_yaml_cached(tmp_path / "missing.yaml", RiskLimitsConfig))


def test_load_yaml_cached_non_dataclass_raises(tmp_path: Path):
    cfg_file = tmp_path / "any.yaml"
    cfg_file.write_text("a: 1\n", encoding="utf-8")

    class NotADataclass:
        pass

    with pytest.raises(TypeError):
        _load_yaml_cached(cfg_file, NotADataclass)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# sizing.py & risk_manager.py tests
# ---------------------------------------------------------------------------


def test_bracket_and_position_sizing_decimal_precision():
    bracket = build_bracket_plan(
        side="BUY",
        entry_price=Decimal("100.00"),
        atr=Decimal("2.50"),
        stop_atr_mult=Decimal("1.5"),
        take_profit_atr_mult=Decimal("3.0"),
    )
    assert bracket.entry_price == Decimal("100.00")
    assert bracket.stop_loss == Decimal("96.25")
    assert bracket.take_profit == Decimal("107.50")
    assert bracket.stop_distance_per_unit == Decimal("3.75")

    # $50,000 equity * 1.00% = $500 risk budget / $3.75 stop distance = 133.33 -> 133 shares
    size = calculate_position_size(
        account_equity=Decimal("50000.00"),
        risk_per_trade_pct=Decimal("1.00"),
        entry_price=bracket.entry_price,
        stop_loss=bracket.stop_loss,
        max_position_notional_pct=Decimal("50.00"),
        allow_fractional=False,
    )
    assert size.quantity == Decimal("133")
    assert size.risk_dollars == Decimal("498.75")
    assert size.limiting_factor == "risk_per_trade_pct"


def test_evaluate_trade_risk_blocks_expired_or_drawdown():
    now = datetime.now(UTC)
    decision = AIResearchDecision(
        ticker="NVDA",
        bias="LONG",
        approved=True,
        conviction=0.80,
        sentiment_score=0.65,
        risk_per_trade_pct=1.0,
        stop_atr_mult=1.5,
        take_profit_atr_mult=3.0,
        ttl_minutes=15,
        issued_at=now - timedelta(minutes=20),  # Expired
    )
    portfolio = PortfolioSnapshot(account_equity=Decimal("50000.00"))

    expired_res = evaluate_trade_risk(
        decision=decision,
        portfolio=portfolio,
        entry_price=Decimal("140.00"),
        atr=Decimal("3.00"),
        now=now,
    )
    assert not expired_res.allowed
    assert "expired" in expired_res.reason.lower()

    # Valid TTL, but daily loss limit hit
    fresh_decision = decision.model_copy(update={"issued_at": now})
    drawdown_portfolio = PortfolioSnapshot(
        account_equity=Decimal("50000.00"),
        realized_pnl_today=Decimal("-500.00"),
    )
    dd_res = evaluate_trade_risk(
        decision=fresh_decision,
        portfolio=drawdown_portfolio,
        entry_price=Decimal("140.00"),
        atr=Decimal("3.00"),
        limits=RiskLimitsConfig(max_daily_loss_dollars=Decimal("500.00")),
        now=now,
    )
    assert not dd_res.allowed
    assert "daily loss limit" in dd_res.reason.lower()
