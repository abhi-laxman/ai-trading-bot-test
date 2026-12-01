from dataclasses import dataclass

import pandas as pd
import pandas_ta_classic as ta


@dataclass(frozen=True)
class TechnicalSummary:
    close: float
    vwap: float
    ema_9: float
    ema_21: float
    atr: float
    atr_pct: float
    rvol: float
    above_vwap: bool
    high_volatility: bool
    snapshot_text: str


def build_technical_summary(
    df: pd.DataFrame,
    *,
    atr_length: int = 14,
    high_vol_atr_pct: float = 1.25,
    high_vol_rvol: float = 2.5,
) -> TechnicalSummary:
    """Expects intraday DataFrame indexed by
    UTC timestamp with ['open','high','low','close','volume']."""
    if df.empty or len(df) < max(atr_length + 2, 22):
        raise ValueError("Insufficient intraday bars to compute technical summary")

    out = df.copy()
    out["vwap"] = ta.vwap(out["high"], out["low"], out["close"], out["volume"])
    out["atr"] = ta.atr(out["high"], out["low"], out["close"], length=atr_length)
    out["ema_9"] = ta.ema(out["close"], length=9)
    out["ema_21"] = ta.ema(out["close"], length=21)

    vol_baseline = out["volume"].rolling(20).mean()
    out["rvol"] = out["volume"] / vol_baseline.replace(0, pd.NA)

    last = out.iloc[-1]
    close = float(last["close"])
    vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else close
    ema_9 = float(last["ema_9"]) if pd.notna(last["ema_9"]) else close
    ema_21 = float(last["ema_21"]) if pd.notna(last["ema_21"]) else close
    atr = float(last["atr"]) if pd.notna(last["atr"]) else 0.0
    rvol = float(last["rvol"]) if pd.notna(last["rvol"]) else 1.0

    atr_pct = (atr / close * 100.0) if close > 0 else 0.0
    above_vwap = close >= vwap
    high_volatility = (atr_pct >= high_vol_atr_pct) or (rvol >= high_vol_rvol)

    vwap_pos = "ABOVE" if above_vwap else "BELOW"
    ema_trend = "BULLISH (9>21)" if ema_9 >= ema_21 else "BEARISH (9<21)"
    vol_regime = "HIGH" if high_volatility else "NORMAL"

    snapshot_text = (
        f"Last Close: ${close:.2f} | VWAP: ${vwap:.2f} ({vwap_pos}) | "
        f"9-EMA: ${ema_9:.2f}, 21-EMA: ${ema_21:.2f} ({ema_trend}) | "
        f"ATR({atr_length}): ${atr:.2f} ({atr_pct:.2f}%) | "
        f"RVOL: {rvol:.2f}x | Volatility Regime: {vol_regime}"
    )

    return TechnicalSummary(
        close=close,
        vwap=vwap,
        ema_9=ema_9,
        ema_21=ema_21,
        atr=atr,
        atr_pct=atr_pct,
        rvol=rvol,
        above_vwap=above_vwap,
        high_volatility=high_volatility,
        snapshot_text=snapshot_text,
    )
