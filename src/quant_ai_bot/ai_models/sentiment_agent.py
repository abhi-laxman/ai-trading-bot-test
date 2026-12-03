from pathlib import Path

from quant_ai_bot.ai_models.model_router import (
    invoke_text_with_fallback,
    select_model_chain,
)
from quant_ai_bot.dataclasses import SentimentReport
from quant_ai_bot.paths import DEFAULT_MODELS_CONFIG_PATH

# @dataclass(frozen=True)
# class SentimentReport:
#     ticker: str
#     summary: str
#     model_used: str
#     headline_count: int


def analyze_sentiment(
    ticker: str,
    headlines: list[str],
    *,
    high_volatility: bool = False,
    breaking_catalyst: bool = False,
    override_models: list[str] | None = None,
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
    **kwargs,
) -> SentimentReport:
    """Run Tier 1 headline triage and catalyst extraction for intraday trading."""
    clean_ticker = ticker.strip().upper()
    clean_headlines = [h.strip() for h in headlines if h and h.strip()]

    if not clean_headlines:
        return SentimentReport(
            ticker=clean_ticker,
            summary="No fresh headlines provided; treat news catalyst momentum as neutral.",
            model_used="none (no headlines)",
            headline_count=0,
        )

    specs = select_model_chain(
        "triage",
        high_volatility=high_volatility,
        breaking_catalyst=breaking_catalyst,
        override_models=override_models,
        config_path=config_path,
    )

    bullet_list = "\n".join(f"- {h}" for h in clean_headlines)
    prompt = (
        f"You are an intraday news triage analyst for {clean_ticker}.\n"
        "Analyze these headlines strictly for short-term intraday trading relevance.\n"
        "Provide:\n"
        "1. Overall headline sentiment (-1.0 very bearish to +1.0 very bullish) and confidence.\n"
        "2. Key catalysts (earnings, guidance, FDA, M&A, macro, analyst calls, halts).\n"
        "3. Binary/headline risk flags (e.g., scheduled release, rumor vs. confirmed news).\n"
        "Keep it concise and factual.\n\n"
        f"Headlines:\n{bullet_list}"
    )

    summary, model_used = invoke_text_with_fallback(prompt, specs, config_path=config_path)
    return SentimentReport(
        ticker=clean_ticker,
        summary=summary,
        model_used=model_used,
        headline_count=len(clean_headlines),
    )
