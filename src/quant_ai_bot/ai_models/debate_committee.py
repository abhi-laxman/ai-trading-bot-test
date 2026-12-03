from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from quant_ai_bot.ai_models.bull_bear_agents import analyze_bear_case, analyze_bull_case
from quant_ai_bot.ai_models.risk_gate_agent import evaluate_committee_risk
from quant_ai_bot.ai_models.sentiment_agent import analyze_sentiment
from quant_ai_bot.paths import DEFAULT_MODELS_CONFIG_PATH
from quant_ai_bot.schemas import AIResearchDecision


def _merge_dicts(left: dict[str, str] | None, right: dict[str, str] | None) -> dict[str, str]:
    merged = dict(left or {})
    if right:
        merged.update(right)
    return merged


class CommitteeState(TypedDict):
    ticker: str
    headlines: list[str]
    tech_snapshot: str
    high_volatility: bool
    breaking_catalyst: bool
    model_overrides: (
        dict[str, list[str]] | None
    )  # {"bull": ["gpt-4"], "bear": ["gpt-4"], "triage": ["gpt-4"], "risk": ["gpt-4"]}
    config_path: Path | None

    sentiment_notes: str
    bull_argument: str
    bear_argument: str
    models_used: Annotated[dict[str, str], _merge_dicts]
    errors: Annotated[list[str], add]
    decision: AIResearchDecision | None


def _cfg_path(state: CommitteeState) -> Path:
    return state.get("config_path") or DEFAULT_MODELS_CONFIG_PATH


def _record_model(state: CommitteeState, step: str, model_label: str) -> dict[str, str]:
    updated = dict(state.get("models_used") or {})
    updated[step] = model_label
    return updated


def sentiment_node(state: CommitteeState) -> dict:
    overrides = (state.get("model_overrides") or {}).get("triage")

    try:
        report = analyze_sentiment(
            state["ticker"],
            state.get("headlines") or [],
            high_volatility=state.get("high_volatility", False),
            breaking_catalyst=state.get("breaking_catalyst", False),
            override_models=overrides,
            config_path=_cfg_path(state),
        )
        return {
            "sentiment_notes": report.summary,
            "models_used": {
                "sentiment": report.model_used
            },  # _record_model(state, "sentiment", report.model_used),
        }
    except Exception as exc:
        errs = list(state.get("errors") or []) + [f"sentiment: {exc}"]  # noqa: F841
        return {
            "sentiment_notes": f"Sentiment analysis unavailable ({exc}).",
            "models_used": {
                "sentiment": "fallback-error"
            },  # _record_model(state, "sentiment", "fallback-error"),
            "errors": [f"sentiment: {exc}"],
        }


def bull_node(state: CommitteeState) -> dict:
    overrides = (state.get("model_overrides") or {}).get("bull")
    try:
        arg = analyze_bull_case(
            state["ticker"],
            sentiment_notes=state.get("sentiment_notes", ""),
            tech_snapshot=state.get("tech_snapshot", "N/A"),
            high_volatility=state.get("high_volatility", False),
            breaking_catalyst=state.get("breaking_catalyst", False),
            override_models=overrides,
            config_path=_cfg_path(state),
        )
        return {
            "bull_argument": arg.argument,
            "models_used": {
                "bull": arg.model_used
            },  # _record_model(state, "bull", arg.model_used),
        }
    except Exception as exc:
        errs = list(state.get("errors") or []) + [f"bull: {exc}"]  # noqa: F841
        return {
            "bull_argument": f"Bull case unavailable due to model error: {exc}",
            "models_used": {
                "bull": "fallback-error"
            },  # _record_model(state, "bull", "fallback-error"),
            "errors": [f"bull: {exc}"],
        }


def bear_node(state: CommitteeState) -> dict:
    overrides = (state.get("model_overrides") or {}).get("bear")
    try:
        arg = analyze_bear_case(
            state["ticker"],
            sentiment_notes=state.get("sentiment_notes", ""),
            tech_snapshot=state.get("tech_snapshot", "N/A"),
            high_volatility=state.get("high_volatility", False),
            breaking_catalyst=state.get("breaking_catalyst", False),
            override_models=overrides,
            config_path=_cfg_path(state),
        )
        return {
            "bear_argument": arg.argument,
            "models_used": {
                "bear": arg.model_used
            },  # _record_model(state, "bear", arg.model_used),
        }
    except Exception as exc:
        errs = list(state.get("errors") or []) + [f"bear: {exc}"]  # noqa: F841
        return {
            "bear_argument": f"Bear case unavailable due to model error: {exc}",
            "models_used": {
                "bear": "fallback-error"
            },  # _record_model(state, "bear", "fallback-error"),
            "errors": [f"bear: {exc}"],
        }


def risk_gate_node(state: CommitteeState) -> dict:
    overrides = (state.get("model_overrides") or {}).get("risk")
    try:
        result = evaluate_committee_risk(
            state["ticker"],
            sentiment_notes=state.get("sentiment_notes", ""),
            bull_argument=state.get("bull_argument", ""),
            bear_argument=state.get("bear_argument", ""),
            tech_snapshot=state.get("tech_snapshot", "N/A"),
            high_volatility=state.get("high_volatility", False),
            breaking_catalyst=state.get("breaking_catalyst", False),
            override_models=overrides,
            prior_models_used=state.get("models_used"),
            config_path=_cfg_path(state),
        )

        # errs = list(state.get("errors") or [])
        # if result.failed and result.error:
        #     errs.append(f"risk_gate: {result.error}")

        return {
            "decision": result.decision,
            "models_used": {"risk": result.decision.models_used},
            # "errors": errs,
        }
    except Exception as exc:
        errs = list(state.get("errors") or []) + [f"risk_gate: {exc}"]  # noqa: F841
        return {
            "decision": AIResearchDecision(
                approved=False,
                bias="FLAT",
                risk_per_trade_pct=0.25,
                models_used={"risk": "fallback-error"},
            ),
            "models_used": {"risk": "fallback-error"},
            "errors": [f"risk: {exc}"],
        }


def build_debate_committee():
    builder = StateGraph(CommitteeState)

    builder.add_node("sentiment", sentiment_node)
    builder.add_node("bull", bull_node)
    builder.add_node("bear", bear_node)
    builder.add_node("risk_gate", risk_gate_node)

    builder.add_edge(START, "sentiment")
    builder.add_edge("sentiment", "bull")
    builder.add_edge("sentiment", "bear")
    builder.add_edge(["bull", "bear"], "risk_gate")
    builder.add_edge("risk_gate", END)

    return builder.compile()


debate_committee = build_debate_committee()
