from datetime import UTC, datetime
from pathlib import Path

from quant_ai_bot.ai_models.model_router import (
    invoke_structured_with_fallback,
    select_model_chain,
)
from quant_ai_bot.dataclasses import RiskGateResult
from quant_ai_bot.paths import DEFAULT_MODELS_CONFIG_PATH
from quant_ai_bot.schemas import AIResearchDecision

# @dataclass(frozen=True)
# class RiskGateResult:
#     decision: AIResearchDecision
#     model_used: str
#     failed: bool = False
#     error: str | None = None


def evaluate_committee_risk(
    ticker: str,
    *,
    sentiment_notes: str = "",
    bull_argument: str = "",
    bear_argument: str = "",
    tech_snapshot: str = "N/A",
    high_volatility: bool = False,
    breaking_catalyst: bool = False,
    override_models: list[str] | None = None,
    prior_models_used: dict[str, str] | None = None,
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
    now: datetime | None = None,
) -> RiskGateResult:
    """Synthesize sentiment + bull/bear debate + technicals into an AIResearchDecision."""
    clean_ticker = ticker.strip().upper()
    now_utc = (
        now.astimezone(UTC)
        if (now is not None and now.tzinfo is not None)
        else (now.replace(tzinfo=UTC) if now is not None else datetime.now(UTC))
    )

    models_used = dict(prior_models_used or {})
    specs = select_model_chain(
        "risk",
        high_volatility=high_volatility,
        breaking_catalyst=breaking_catalyst,
        override_models=override_models,
        config_path=config_path,
    )

    prompt = (
        f"You are the intraday Risk Gatekeeper for {clean_ticker}.\n"
        f"Current UTC timestamp: {now_utc.isoformat()}.\n"
        "Review the sentiment notes, opposing Bull and Bear arguments, and technical snapshot.\n"
        "Decision rules:\n"
        "- Only set approved=True with bias='LONG' or bias='SHORT' when there is a clear, "
        "catalyst- and structure-supported intraday edge.\n"
        "- If the debate is evenly split, headlines are stale/noisy, or intraday chop/risk is too high, "  # noqa: E501
        "set approved=False and bias='FLAT'.\n"
        "- Keep risk_per_trade_pct conservative (0.25 to 1.0); scale it down when volatility "
        "is high or bear risks are elevated.\n"
        "- Set stop_atr_mult and take_profit_atr_mult appropriate for intraday volatility, "
        "and set ttl_minutes for how long this thesis remains valid.\n"
        "- Populate sentiment_score (-1.0 to +1.0), conviction (0.0 to 1.0), "
        "catalyst_summary, bull_case, bear_case, and rationale.\n\n"
        f"Sentiment Notes:\n{sentiment_notes.strip() or 'None provided.'}\n\n"
        f"Bull Argument:\n{bull_argument.strip() or 'None provided.'}\n\n"
        f"Bear Argument:\n{bear_argument.strip() or 'None provided.'}\n\n"
        f"Technical Snapshot:\n{tech_snapshot.strip() or 'N/A'}"
    )

    try:
        raw_decision, used_model = invoke_structured_with_fallback(
            prompt,
            AIResearchDecision,
            specs,
            config_path=config_path,
        )
        models_used["risk_gate"] = used_model
        normalized = raw_decision.model_copy(
            update={
                "ticker": clean_ticker,
                "issued_at": now_utc,
                "models_used": models_used,
            }
        )
        return RiskGateResult(
            decision=normalized,
            model_used=used_model,
            failed=False,
        )
    except Exception as exc:
        models_used["risk_gate"] = "fallback-error"
        fail_closed = AIResearchDecision(
            ticker=clean_ticker,
            bias="FLAT",
            approved=False,
            conviction=0.0,
            catalyst_summary=sentiment_notes.strip()[:300],
            bull_case=bull_argument.strip()[:500],
            bear_case=bear_argument.strip()[:500],
            rationale=f"Fail-closed to FLAT due to risk gate error: {exc}",
            issued_at=now_utc,
            models_used=models_used,
        )
        return RiskGateResult(
            decision=fail_closed,
            model_used="fallback-error",
            failed=True,
            error=str(exc),
        )
