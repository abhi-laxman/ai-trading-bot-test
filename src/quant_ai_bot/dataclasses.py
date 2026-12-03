from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from quant_ai_bot.schemas import AIResearchDecision, TradeIntent

# intraday_technicals.py


@dataclass(frozen=True)
class TechnicalsConfig:
    atr_length: int = 14
    fast_ema_length: int = 9
    slow_ema_length: int = 21
    min_rvol: float = 1.0
    require_vwap_alignment: bool = True
    require_ema_alignment: bool = True
    high_vol_atr_pct: float = 1.25
    high_vol_rvol: float = 2.5


@dataclass(frozen=True)
class TechnicalSummaryConfig:
    atr_length: int = 14
    high_vol_atr_pct: float = 1.25
    high_vol_rvol: float = 2.5


@dataclass(frozen=True)
class TechnicalSummary:
    close: float
    vwap: float
    ema_fast: float
    ema_slow: float
    atr: float
    atr_pct: float
    rvol: float
    above_vwap: bool
    high_volatility: bool
    snapshot_text: str


# hybrid_daytrade.py
@dataclass(frozen=True)
class IntradayStrategyConfig:
    atr_length: int = 14
    fast_ema_length: int = 9
    slow_ema_length: int = 21
    min_rvol: float = 1.0
    require_vwap_alignment: bool = True
    require_ema_alignment: bool = True


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    temperature: float = 0.0
    reasoning_effort: str | None = None
    timeout_seconds: int = 25
    max_retries: int = 1


@dataclass(frozen=True)
class BracketPlan:
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal | None
    stop_distance_per_unit: Decimal


@dataclass(frozen=True)
class PositionSizePlan:
    quantity: Decimal
    risk_dollars: Decimal
    notional_dollars: Decimal
    limiting_factor: str


@dataclass(frozen=True)
class RiskLimitsConfig:
    """Hard portfolio and intraday risk limits (mirrors configs/risk_limits.yaml)."""

    max_daily_loss_dollars: Decimal = Decimal("500.00")
    max_risk_per_trade_pct: Decimal = Decimal("1.00")
    min_risk_per_trade_pct: Decimal = Decimal("0.10")
    max_position_notional_pct: Decimal = Decimal("25.00")
    max_open_positions: int = 5
    min_conviction: float = 0.55
    min_abs_sentiment: float = 0.15
    max_spread_bps: Decimal = Decimal("15.0")
    allow_fractional_shares: bool = False
    tick_size: Decimal = Decimal("0.01")
    kill_switch_active: bool = False


@dataclass
class PortfolioSnapshot:
    account_equity: Decimal
    realized_pnl_today: Decimal = Decimal("0.00")
    unrealized_pnl_today: Decimal = Decimal("0.00")
    open_positions_count: int = 0
    open_tickers: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class RiskEvaluationResult:
    allowed: bool
    reason: str
    intent: TradeIntent | None = None
    bracket: BracketPlan | None = None


@dataclass(frozen=True)
class DebateArgument:
    ticker: str
    stance: Literal["BULL", "BEAR"]
    argument: str
    model_used: str
    used_sentiment: bool


@dataclass(frozen=True)
class RiskGateResult:
    decision: AIResearchDecision
    model_used: str
    failed: bool = False
    error: str | None = None


@dataclass(frozen=True)
class SentimentReport:
    ticker: str
    summary: str
    model_used: str
    headline_count: int


@dataclass(frozen=True)
class NewsItemConfig:
    max_age_minutes: int = 180
    max_items: int = 8


@dataclass(frozen=True)
class NewsItem:
    title: str
    source: str
    published_at: datetime
    url: str = ""

    def formatted(self, now: datetime | None = None) -> str:
        ref = now or datetime.now(UTC)
        pub = (
            self.published_at if self.published_at.tzinfo else self.published_at.replace(tzinfo=UTC)
        )
        age_mins = max(0, int((ref - pub.astimezone(UTC)).total_seconds() // 60))
        src = self.source.strip() or "Wire"
        return f"[{age_mins}m ago | {src}] {self.title.strip()}"
