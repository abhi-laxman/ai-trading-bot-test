import os
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from quant_ai_bot.dataclasses import ModelSpec
from quant_ai_bot.paths import DEFAULT_MODELS_CONFIG_PATH

# from dotenv import load_dotenv

# load_dotenv()

SchemaT = TypeVar("SchemaT", bound=BaseModel)
TaskRole = Literal["triage", "debate", "risk"]

# DEFAULT_MODELS_CONFIG_PATH = Path("configs/models.yaml")


# @dataclass(frozen=True)
# class ModelSpec:
#     model_id: str
#     temperature: float = 0.0
#     reasoning_effort: str | None = None
#     timeout_seconds: int = 25
#     max_retries: int = 1


_CONFIG_CACHE: tuple[float, dict] | None = None
_MODEL_CACHE: dict[ModelSpec, ChatOpenAI] = {}


def load_models_config(config_path: Path = DEFAULT_MODELS_CONFIG_PATH) -> dict:
    global _CONFIG_CACHE
    if not config_path.exists():
        raise FileNotFoundError(f"Model config not found: {config_path}")

    mtime = config_path.stat().st_mtime
    if _CONFIG_CACHE is not None and _CONFIG_CACHE[0] == mtime:
        return _CONFIG_CACHE[1]

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    _CONFIG_CACHE = (mtime, data)
    return data


def build_chat_model(spec: ModelSpec, config_path: Path = DEFAULT_MODELS_CONFIG_PATH) -> ChatOpenAI:
    if spec in _MODEL_CACHE:
        return _MODEL_CACHE[spec]

    cfg = load_models_config(config_path)
    provider_cfg = cfg.get("provider", {})
    base_url_env = provider_cfg.get("base_url", "MODEL_URL")
    base_url = os.environ.get(base_url_env)
    api_key_env = provider_cfg.get("api_key_env", "OPENROUTER_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise OSError(f"Missing required environment variable: {api_key_env}")

    extra_body: dict = {}
    if spec.reasoning_effort:
        extra_body["reasoning"] = {"effort": spec.reasoning_effort}

    kwargs: dict = {
        "model": spec.model_id,
        "api_key": api_key,
        "base_url": base_url,
        "temperature": spec.temperature,
        "timeout": spec.timeout_seconds,
        "max_retries": spec.max_retries,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    client = ChatOpenAI(**kwargs)

    # client = ChatOpenAI(
    #     model=spec.model_id,
    #     api_key=api_key,
    #     base_url=base_url,
    #     temperature=spec.temperature,
    #     timeout=spec.timeout_seconds,
    #     max_retries=spec.max_retries,
    #     model_kwargs={"extra_body": extra_body} if extra_body else {},
    # )
    _MODEL_CACHE[spec] = client
    return client


def select_model_chain(
    role: TaskRole,
    *,
    high_volatility: bool = False,
    breaking_catalyst: bool = False,
    override_models: list[str] | None = None,  #
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
) -> list[ModelSpec]:
    cfg = load_models_config(config_path)
    provider_cfg = cfg.get("provider", {})
    timeout_s = int(provider_cfg.get("timeout_seconds", 25))
    retries = int(provider_cfg.get("max_retries", 1))

    role_cfg = (cfg.get("roles") or {}).get(role, {})
    base_temp = float(role_cfg.get("temperature", 0.0))
    base_effort = role_cfg.get("reasoning_effort")
    candidates = override_models or list(role_cfg.get("candidates") or ["openrouter/free"])

    chain = [
        ModelSpec(
            model_id=m,
            temperature=base_temp,
            reasoning_effort=base_effort,
            timeout_seconds=timeout_s,
            max_retries=retries,
        )
        for m in candidates
    ]

    esc_cfg = cfg.get("escalation") or {}
    should_escalate = (
        bool(esc_cfg.get("enabled", True))
        and role in ("debate", "risk")
        and (
            (high_volatility and bool(esc_cfg.get("trigger_on_high_volatility", True)))
            or (breaking_catalyst and bool(esc_cfg.get("trigger_on_breaking_catalyst", True)))
        )
    )

    if should_escalate:
        esc_effort = esc_cfg.get("reasoning_effort") or base_effort
        prepend = list(esc_cfg.get("prepend_models") or [])
        existing_ids = {s.model_id for s in chain}
        extras = [
            ModelSpec(
                model_id=m,
                temperature=base_temp,
                reasoning_effort=esc_effort,
                timeout_seconds=timeout_s,
                max_retries=retries,
            )
            for m in prepend
            if m not in existing_ids
        ]
        upgraded = [
            ModelSpec(
                model_id=s.model_id,
                temperature=s.temperature,
                reasoning_effort=esc_effort,
                timeout_seconds=s.timeout_seconds,
                max_retries=s.max_retries,
            )
            for s in chain
        ]
        return extras + upgraded

    return chain


def invoke_text_with_fallback(
    prompt: str,
    specs: list[ModelSpec],
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
) -> tuple[str, str]:
    errors: list[str] = []
    for spec in specs:
        try:
            llm = build_chat_model(spec, config_path=config_path)
            msg: BaseMessage = llm.invoke(prompt)
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if content.strip():
                return content, spec.model_id
            errors.append(f"{spec.model_id}: empty response")
        except Exception as exc:
            errors.append(f"{spec.model_id}: {exc}")

    raise RuntimeError(f"All models failed in fallback chain: {' | '.join(errors)}")


def invoke_structured_with_fallback(
    prompt: str,
    schema: type[SchemaT],
    specs: list[ModelSpec],
    config_path: Path = DEFAULT_MODELS_CONFIG_PATH,
) -> tuple[SchemaT, str]:
    errors: list[str] = []
    for spec in specs:
        base_llm = build_chat_model(spec, config_path=config_path)
        for method in ("json_schema", "json_mode"):
            try:
                structured: Runnable = base_llm.with_structured_output(schema, method=method)
                result = structured.invoke(prompt)
                if isinstance(result, schema):
                    return result, f"{spec.model_id} ({method})"
                errors.append(f"{spec.model_id} [{method}]: unexpected type {type(result)}")
            except Exception as exc:
                errors.append(f"{spec.model_id} [{method}]: {exc}")

    raise RuntimeError(f"Structured output failed across chain: {' | '.join(errors)}")
