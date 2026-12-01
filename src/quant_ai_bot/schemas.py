from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TradeBias = Literal["LONG", "SHORT", "FLAT"]
OrderSide = Literal["BUY", "SELL"]


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class AIResearchDecision(BaseModel):
    """Output produced by the AI debate & risk gatekeeper layer."""

    ticker: str = Field(min_length=1, max_length=20)
    bias: TradeBias = "FLAT"
    approved: bool = False
    conviction: float = Field(ge=0.0, le=1.0, default=0.0)
    risk_per_trade_pct: float = Field(ge=0.05, le=2.0, default=0.5)
    stop_atr_mult: float = Field(ge=0.5, le=5.0, default=1.5)
    take_profit_atr_mult: float = Field(ge=0.5, le=10.0, default=3.0)

    sentiment_score: float = Field(ge=-1.0, le=1.0, default=0.0)
    catalyst_summary: str = Field(default="")
    bull_case: str = Field(default="")
    bear_case: str = Field(default="")
    rationale: str = Field(default="")

    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ttl_minutes: int = Field(ge=1, le=480, default=30)
    models_used: dict[str, str] = Field(default_factory=dict)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("issued_at")
    @classmethod
    def normalize_issued_at(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def validate_approval_consistency(self) -> "AIResearchDecision":
        if self.approved and self.bias == "FLAT":
            self.approved = False
        if not self.approved:
            self.bias = "FLAT"
        return self

    @property
    def expires_at(self) -> datetime:
        return self.issued_at + timedelta(minutes=self.ttl_minutes)

    def is_expired(self, now: datetime | None = None) -> bool:
        current = _ensure_utc(now) if now is not None else datetime.now(UTC)
        return current > self.expires_at


class TradeIntent(BaseModel):
    """Deterministic, risk-approved intraday order specification."""

    ticker: str = Field(min_length=1, max_length=20)
    side: OrderSide
    quantity: Decimal = Field(gt=Decimal("0"))
    entry_price: float = Field(gt=0.0)
    stop_loss: Decimal | None = Field(default=None, gt=Decimal("0"))
    take_profit: Decimal | None = Field(default=None, gt=Decimal("0"))

    risk_dollars: float = Field(gt=0.0)
    conviction: float = Field(ge=0.0, le=1.0)
    trigger_reason: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("created_at")
    @classmethod
    def normalize_created_at(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def validate_bracket_levels(self) -> "TradeIntent":
        entry_dec = Decimal(str(self.entry_price))
        if self.side == "BUY":
            if self.stop_loss is not None and self.stop_loss >= entry_dec:
                raise ValueError("BUY stop_loss must be strictly below entry_price")
            if self.take_profit is not None and self.take_profit <= entry_dec:
                raise ValueError("BUY take_profit must be strictly above entry_price")
        elif self.side == "SELL":
            if self.stop_loss is not None and self.stop_loss <= entry_dec:
                raise ValueError("SELL stop_loss must be strictly above entry_price")
            if self.take_profit is not None and self.take_profit >= entry_dec:
                raise ValueError("SELL take_profit must be strictly below entry_price")
        return self
