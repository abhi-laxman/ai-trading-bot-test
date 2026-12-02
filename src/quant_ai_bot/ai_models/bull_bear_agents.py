from pathlib import Path

from quant_ai_bot.ai_models.model_router import (
    invoke_text_with_fallback,
    select_model_chain,
)
from quant_ai_bot.dataclasses import DebateArgument
from quant_ai_bot.paths import DEFAULT_MODELS_CONFIG_PATH

# DebateStance = Literal["BULL", "BEAR"]


# @dataclass(frozen=True)
# class DebateArgument:
#     ticker: str
#     stance: DebateStance
#     argument: str
#     model_used: str
#     used_sentiment: bool


def analyze_bull_case(
    ticker: str,
    *,
    sentiment_notes: str = "",
    tech_snapshot: str = "N/A",
    high_volatility: bool = False,
    breaking_catalyst: bool = False,
    override_models: list[str] | None = None,
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
) -> DebateArgument:
    """Build the strongest intraday bullish thesis for a ticker."""
    clean_ticker = ticker.strip().upper()
    clean_sentiment = sentiment_notes.strip()
    clean_tech = tech_snapshot.strip() or "N/A"

    specs = select_model_chain(
        "debate",
        high_volatility=high_volatility,
        breaking_catalyst=breaking_catalyst,
        override_models=override_models,
        config_path=config_path,
    )

    prompt = (
        f"You are the Bull Researcher on an intraday trading desk for {clean_ticker}.\n"
        "Build the strongest concise case for a LONG intraday trade.\n"
        "Focus on:\n"
        "1. Catalyst strength and continuation potential.\n"
        "2. Alignment with intraday trend, VWAP/EMA structure, and volume.\n"
        "3. Clear invalidation / risk level to watch.\n"
        "Stay grounded in the provided data; do not invent prices or news.\n\n"
        f"Sentiment & Catalyst Notes:\n{clean_sentiment or 'None provided.'}\n\n"
        f"Technical Snapshot:\n{clean_tech}"
    )

    argument, model_used = invoke_text_with_fallback(prompt, specs, config_path=config_path)
    return DebateArgument(
        ticker=clean_ticker,
        stance="BULL",
        argument=argument,
        model_used=model_used,
        used_sentiment=bool(clean_sentiment),
    )


def analyze_bear_case(
    ticker: str,
    *,
    sentiment_notes: str = "",
    tech_snapshot: str = "N/A",
    high_volatility: bool = False,
    breaking_catalyst: bool = False,
    override_models: list[str] | None = None,
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
) -> DebateArgument:
    """Challenge the trade and build the strongest intraday bearish / risk thesis."""
    clean_ticker = ticker.strip().upper()
    clean_sentiment = sentiment_notes.strip()
    clean_tech = tech_snapshot.strip() or "N/A"

    specs = select_model_chain(
        "debate",
        high_volatility=high_volatility,
        breaking_catalyst=breaking_catalyst,
        override_models=override_models,
        config_path=config_path,
    )

    prompt = (
        f"You are the Bear Researcher on an intraday trading desk for {clean_ticker}.\n"
        "Actively challenge the trade and build the strongest concise case for why "
        "a LONG setup could fail or why a SHORT / stand-aside stance is warranted.\n"
        "Focus on:\n"
        "1. Fakeout, bull-trap, or fade-the-news risk.\n"
        "2. Overhead resistance, VWAP rejection, or weak volume confirmation.\n"
        "3. Volatility spikes, wide spreads/slippage, or event/macro headwinds.\n"
        "Stay grounded in the provided data; do not invent prices or news.\n\n"
        f"Sentiment & Catalyst Notes:\n{clean_sentiment or 'None provided.'}\n\n"
        f"Technical Snapshot:\n{clean_tech}"
    )

    argument, model_used = invoke_text_with_fallback(prompt, specs, config_path=config_path)
    return DebateArgument(
        ticker=clean_ticker,
        stance="BEAR",
        argument=argument,
        model_used=model_used,
        used_sentiment=bool(clean_sentiment),
    )
