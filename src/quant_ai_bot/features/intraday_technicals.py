import pandas as pd
import pandas_ta_classic as ta

from quant_ai_bot.config import _load_yaml_cached
from quant_ai_bot.dataclasses import TechnicalsConfig, TechnicalSummary
from quant_ai_bot.paths import DEFAULT_TECHNICAL_SUMMARY_CONFIG_YAML


def _compute_trigger_indicators(
    df: pd.DataFrame,
    cfg: TechnicalsConfig,
) -> pd.DataFrame:
    out = df.copy()
    out["vwap"] = ta.vwap(out["high"], out["low"], out["close"], out["volume"])
    out["atr"] = ta.atr(out["high"], out["low"], out["close"], length=cfg.atr_length)
    out["ema_fast"] = ta.ema(out["close"], length=cfg.fast_ema_length)
    out["ema_slow"] = ta.ema(out["close"], length=cfg.slow_ema_length)
    vol_ma = out["volume"].rolling(20).mean()
    out["rvol"] = out["volume"] / vol_ma.replace(0, pd.NA)
    return out


def build_technical_summary(
    df: pd.DataFrame,
    technical_cfg: TechnicalsConfig,
) -> TechnicalSummary:
    """Expects intraday DataFrame indexed by
    UTC timestamp with ['open','high','low','close','volume']."""

    technical_cfg = (
        technical_cfg
        or TechnicalsConfig(
            **_load_yaml_cached(DEFAULT_TECHNICAL_SUMMARY_CONFIG_YAML, TechnicalsConfig)
        )
        or TechnicalsConfig()
    )
    if df.empty or len(df) < max(technical_cfg.atr_length + 2, 22):
        raise ValueError("Insufficient intraday bars to compute technical summary")

    # out = df.copy()
    # out["vwap"] = ta.vwap(out["high"], out["low"], out["close"], out["volume"])
    # out["atr"] = ta.atr(out["high"], out["low"], out["close"], length=atr_length)
    # out["ema_fast"] = ta.ema(out["close"], length=9)
    # out["ema_slow"] = ta.ema(out["close"], length=21)

    # vol_baseline = out["volume"].rolling(20).mean()
    # out["rvol"] = out["volume"] / vol_baseline.replace(0, pd.NA)

    out = _compute_trigger_indicators(df, technical_cfg)

    last = out.iloc[-1]
    close = float(last["close"])
    vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else close
    ema_fast = float(last["ema_fast"]) if pd.notna(last["ema_fast"]) else close
    ema_slow = float(last["ema_slow"]) if pd.notna(last["ema_slow"]) else close
    atr = float(last["atr"]) if pd.notna(last["atr"]) else 0.0
    rvol = float(last["rvol"]) if pd.notna(last["rvol"]) else 1.0

    atr_pct = (atr / close * 100.0) if close > 0 else 0.0
    above_vwap = close >= vwap
    high_volatility = (atr_pct >= technical_cfg.high_vol_atr_pct) or (
        rvol >= technical_cfg.high_vol_rvol
    )

    vwap_pos = "ABOVE" if above_vwap else "BELOW"
    ema_trend = "BULLISH (9>21)" if ema_fast >= ema_slow else "BEARISH (9<21)"
    vol_regime = "HIGH" if high_volatility else "NORMAL"

    snapshot_text = (
        f"Last Close: ${close:.2f} | VWAP: ${vwap:.2f} ({vwap_pos}) | "
        f"9-EMA: ${ema_fast:.2f}, 21-EMA: ${ema_slow:.2f} ({ema_trend}) | "
        f"ATR({technical_cfg.atr_length}): ${atr:.2f} ({atr_pct:.2f}%) | "
        f"RVOL: {rvol:.2f}x | Volatility Regime: {vol_regime}"
    )

    return TechnicalSummary(
        close=close,
        vwap=vwap,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        atr=atr,
        atr_pct=atr_pct,
        rvol=rvol,
        above_vwap=above_vwap,
        high_volatility=high_volatility,
        snapshot_text=snapshot_text,
    )
