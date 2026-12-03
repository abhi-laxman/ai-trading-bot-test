import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from quant_ai_bot.ai_models.debate_committee import debate_committee
from quant_ai_bot.config import (
    _load_yaml_cached,
)
from quant_ai_bot.data_ingestion.market_feed import AlpacaMarketFeed
from quant_ai_bot.data_ingestion.news_feed import AlpacaNewsFeed, prepare_headlines
from quant_ai_bot.dataclasses import RiskLimitsConfig, TechnicalsConfig
from quant_ai_bot.execution.broker_client import AlpacaBrokerClient
from quant_ai_bot.features.intraday_technicals import build_technical_summary
from quant_ai_bot.notifications.telegram_bot import TelegramController
from quant_ai_bot.paths import AUDIT_LOG_PATH
from quant_ai_bot.schemas import AIResearchDecision
from quant_ai_bot.strategies.hybrid_daytrade import evaluate_hybrid_signal

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("quant_ai_bot")

# AUDIT_LOG_PATH = Path("data/raw/audit_log.jsonl")


@dataclass
class CachedTickerDecision:
    decision: AIResearchDecision
    headline_fingerprint: tuple[str, ...]


@dataclass(frozen=True)
class BotRuntimeConfig:
    mode: str = "dry-run"
    key_env: str = "test"
    tickers: list[str] = field(default_factory=lambda: ["NVDA", "AAPL", "MSFT"])
    bar_minutes: int = 1
    interval_seconds: int = 15


def _append_audit_record(record: dict) -> None:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def _get_or_refresh_decision(
    *,
    ticker: str,
    headlines: list[str],
    tech_snapshot: str,
    high_volatility: bool,
    breaking_catalyst: bool,
    cache: dict[str, CachedTickerDecision],
    models_config_path: Path,
    now: datetime,
) -> AIResearchDecision:
    """Reuse valid non-expired AI decision unless TTL expired or new breaking news hit."""
    fingerprint = tuple(headlines)
    cached = cache.get(ticker)

    if cached is not None and not cached.decision.is_expired(now):
        headlines_changed = fingerprint != cached.headline_fingerprint
        if not (breaking_catalyst and headlines_changed):
            logger.info(
                "[%s] Reusing cached AI decision (bias=%s, approved=%s, expires=%s)",
                ticker,
                cached.decision.bias,
                cached.decision.approved,
                cached.decision.expires_at.strftime("%H:%M:%S UTC"),
            )
            return cached.decision
        logger.info(
            "[%s] Breaking catalyst detected on fresh headlines — refreshing AI debate.", ticker
        )

    logger.info(
        "[%s] Running AI Debate Committee (high_vol=%s, breaking_catalyst=%s, headlines=%d)...",
        ticker,
        high_volatility,
        breaking_catalyst,
        len(headlines),
    )

    state_input = {
        "ticker": ticker,
        "headlines": headlines,
        "tech_snapshot": tech_snapshot,
        "high_volatility": high_volatility,
        "breaking_catalyst": breaking_catalyst,
        "model_overrides": None,
        "config_path": models_config_path,
        "sentiment_notes": "",
        "bull_argument": "",
        "bear_argument": "",
        "models_used": {},
        "errors": [],
        "decision": None,
    }

    result = debate_committee.invoke(state_input)
    decision: AIResearchDecision = result["decision"]

    # Note : potential to upgrade to save the cache in storage rather than memory,
    # but for now we just keep it in memory for the runtime of the bot.
    cache[ticker] = CachedTickerDecision(decision=decision, headline_fingerprint=fingerprint)

    logger.info(
        "[%s] AI Decision: bias=%s | approved=%s | conv=%.2f | risk=%.2f%% | models=%s",
        ticker,
        decision.bias,
        decision.approved,
        decision.conviction,
        decision.risk_per_trade_pct,
        decision.models_used,
    )
    return decision


def run_cycle(
    *,
    tickers: list[str],
    market_feed: AlpacaMarketFeed,
    news_feed: AlpacaNewsFeed,
    broker: AlpacaBrokerClient | object | None,
    decision_cache: dict[str, CachedTickerDecision],
    strategy_cfg_path: Path,
    risk_cfg_path: Path,
    models_cfg_path: Path,
    bar_minutes: int = 1,
    notification: TelegramController | None = None,
) -> None:
    now = datetime.now(UTC)

    # Hot-reload configs each cycle
    tech_cfg = (
        TechnicalsConfig(**_load_yaml_cached(strategy_cfg_path, TechnicalsConfig))
        or TechnicalsConfig()
    )
    strat_cfg = (
        TechnicalsConfig(**_load_yaml_cached(strategy_cfg_path, TechnicalsConfig))
        or TechnicalsConfig()
    )
    risk_limits = (
        RiskLimitsConfig(**_load_yaml_cached(risk_cfg_path, RiskLimitsConfig)) or RiskLimitsConfig()
    )

    if broker is None:
        logger.warning("No broker configured — dry running trade execution.")

    if risk_limits.kill_switch_active:
        logger.warning("KILL-SWITCH ACTIVE in %s — skipping all evaluations.", risk_cfg_path)
        return

    # telegram = TelegramController()

    portfolio = broker.fetch_portfolio_snapshot()
    logger.info(
        "Portfolio: equity=$%s | daily_pnl=$%s | open_positions=%d/%d (%s)",
        portfolio.account_equity,
        portfolio.realized_pnl_today + portfolio.unrealized_pnl_today,
        portfolio.open_positions_count,
        risk_limits.max_open_positions,
        ",".join(sorted(portfolio.open_tickers)) or "none",
    )

    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        try:
            # 1. Fetch intraday bars & spread
            bars_df = market_feed.get_intraday_bars(
                ticker,
                minutes_per_bar=bar_minutes,
                lookback_minutes=max(180, bar_minutes * 120),
            )
            spread_bps = market_feed.get_spread_bps(ticker)

            # 2. Build deterministic technical summary & volatility flag
            tech = build_technical_summary(bars_df, technical_cfg=tech_cfg)

            # 3. Fetch & filter headlines
            raw_news = news_feed.fetch_recent_news(ticker, lookback_minutes=180)
            headlines, breaking_catalyst = prepare_headlines(raw_news, now=now)

            # 4. Run or reuse AI Debate Committee decision
            decision = _get_or_refresh_decision(
                ticker=ticker,
                headlines=headlines,
                tech_snapshot=tech.snapshot_text,
                high_volatility=tech.high_volatility,
                breaking_catalyst=breaking_catalyst,
                cache=decision_cache,
                models_config_path=models_cfg_path,
                now=now,
            )

            # 5. Deterministic technical trigger + Decimal risk sizing check
            risk_result = evaluate_hybrid_signal(
                decision=decision,
                bars_df=bars_df,
                portfolio=portfolio,
                strategy_cfg=strat_cfg,
                risk_limits=risk_limits,
                spread_bps=spread_bps,
                now=now,
            )

            audit_payload = {
                "timestamp_utc": now.isoformat(),
                "ticker": ticker,
                "spread_bps": str(spread_bps),
                "tech_snapshot": tech.snapshot_text,
                "ai_decision": decision.model_dump(mode="json"),
                "risk_allowed": risk_result.allowed,
                "risk_reason": risk_result.reason,
                "trade_intent": risk_result.intent.model_dump(mode="json")
                if risk_result.intent
                else None,
            }

            if not risk_result.allowed or risk_result.intent is None:
                logger.info("[%s] Blocked: %s", ticker, risk_result.reason)
                _append_audit_record(audit_payload)
                continue

            # orders_state = notification._state
            if notification.orders_halted:
                logger.warning(
                    "[%s] Telegram Order filling halt active (%s) — skipping trade execution.",
                    ticker,
                )
                audit_payload["risk_allowed"] = False
                audit_payload["risk_reason"] = "Orders halted via Telegram (/stop)"
                _append_audit_record(audit_payload)
                continue

            # 6. Execute approved TradeIntent
            receipt = broker.submit_trade_intent(risk_result.intent)
            audit_payload["execution"] = {
                "submitted": receipt.submitted,
                "order_id": receipt.order_id,
                "status": receipt.status,
                "paper": receipt.paper,
            }
            _append_audit_record(audit_payload)

            logger.info(
                "[%s] ORDER SUBMITTED: %s %s @ ~$%.2f | SL=%s | TP=%s | order_id=%s (%s)",
                ticker,
                receipt.side,
                receipt.quantity,
                risk_result.intent.entry_price,
                risk_result.intent.stop_loss,
                risk_result.intent.take_profit,
                receipt.order_id,
                receipt.status,
            )
            notification.send_order_alert(
                ticker=ticker,
                side=receipt.side,
                quantity=receipt.quantity,
                order_id=receipt.order_id,
                status=receipt.status,
                entry_price=risk_result.intent.entry_price,
                stop_loss=risk_result.intent.stop_loss,
                take_profit=risk_result.intent.take_profit,
                paper=receipt.paper,
            )

            # Refresh portfolio snapshot so subsequent tickers in same cycle respect updated position count  # noqa: E501
            portfolio = broker.fetch_portfolio_snapshot()

        except Exception as exc:
            logger.exception("[%s] Cycle error: %s", ticker, exc)


def parse_args_1() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid AI + Quant Intraday Trading Bot")
    parser.add_argument(
        "--mode",
        choices=["dry-run", "paper", "live"],
        default="dry-run",
        help="Execution mode (default: dry-run)",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required safety flag when --mode live is specified",
    )
    parser.add_argument(
        "--key-env",
        choices=["live", "development", "test"],
        default="test",
        help="Environment for API keys (default: test)",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["NVDA", "AAPL", "MSFT"],
        help="Space-separated list of tickers to monitor",
    )
    parser.add_argument(
        "--bar-minutes",
        type=int,
        default=1,
        help="Intraday bar timeframe in minutes (default: 1)",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=15,
        help="Polling interval between cycles in seconds (default: 15)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single cycle and exit (great for initial testing)",
    )
    parser.add_argument(
        "--strategy-config",
        type=Path,
        default=Path("configs/strategies/hybrid_intraday.yaml"),
    )
    parser.add_argument(
        "--risk-config",
        type=Path,
        default=Path("configs/risk_limits.yaml"),
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
    )
    return parser.parse_args()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hybrid AI + Quant Intraday Trading Bot")
    parser.add_argument(
        "--runtime-config",
        type=Path,
        default=Path("configs/runtime.yaml"),
        help="Path to runtime YAML config (mode, key_env, tickers, bar_minutes, interval_seconds)",
    )
    parser.add_argument(
        "--strategy-config",
        type=Path,
        default=Path("configs/intraday_technicals.yaml"),
        help="Path to strategy/technicals YAML config",
    )
    parser.add_argument(
        "--risk-config",
        type=Path,
        default=Path("configs/risk_limits.yaml"),
        help="Path to risk limits YAML config",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
        help="Path to LLM models YAML config",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single cycle and exit",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required safety flag when YAML mode is set to live",
    )
    return parser.parse_args()


def load_bot_runtime_config(path: Path = Path("configs/runtime.yaml")) -> BotRuntimeConfig:
    if not path.exists():
        raise FileNotFoundError(f"Runtime YAML config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level mapping in {path}")

    mode = str(raw.get("mode", "dry-run")).strip().lower()
    if mode not in ("dry-run", "paper", "live"):
        raise ValueError(f"Invalid mode in {path}: {mode}")

    key_env = str(raw.get("key_env", "test")).strip().lower()
    if key_env not in ("live", "development", "test"):
        raise ValueError(f"Invalid key_env in {path}: {key_env}")

    raw_tickers = raw.get("tickers", ["NVDA", "AAPL", "MSFT"])
    if isinstance(raw_tickers, str):
        tickers = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
    elif isinstance(raw_tickers, list):
        tickers = [str(t).strip().upper() for t in raw_tickers if str(t).strip()]
    else:
        raise ValueError(f"Invalid tickers in {path}: expected list or comma-separated string")

    if not tickers:
        raise ValueError(f"At least one ticker must be specified in {path}")

    bar_minutes = int(raw.get("bar_minutes", 1))
    interval_seconds = int(raw.get("interval_seconds", 15))

    if bar_minutes <= 0:
        raise ValueError(f"bar_minutes must be > 0 in {path}")
    if interval_seconds <= 0:
        raise ValueError(f"interval_seconds must be > 0 in {path}")

    return BotRuntimeConfig(
        mode=mode,
        key_env=key_env,
        tickers=tickers,
        bar_minutes=bar_minutes,
        interval_seconds=interval_seconds,
    )


def main() -> None:
    args = parse_args()
    runtime_cfg = load_bot_runtime_config(args.runtime_config)

    os.environ["APP_ENV"] = runtime_cfg.key_env
    load_dotenv(f".env.{runtime_cfg.key_env}")

    trade_broker = os.environ.get("TRADE_BROKER")
    market_data_provider = os.environ.get("MARKET_DATA_PROVIDER")
    news_provider = os.environ.get("NEWS_PROVIDER")

    if runtime_cfg.mode == "live" and not args.confirm_live:
        raise SystemExit("Refusing to start in LIVE mode without --confirm-live flag.")

    dry_run = runtime_cfg.mode == "dry-run"
    paper = runtime_cfg.mode != "live"

    logger.info(
        "Starting quant_ai_bot | mode=%s | tickers=%s | bar=%dm | interval=%ds",
        runtime_cfg.mode.upper(),
        ",".join(t.upper() for t in runtime_cfg.tickers),
        runtime_cfg.bar_minutes,
        runtime_cfg.interval_seconds,
    )

    if market_data_provider and market_data_provider.lower() == "alpaca":
        from quant_ai_bot.data_ingestion.market_feed import AlpacaMarketFeed

        market_feed = AlpacaMarketFeed()
    else:
        raise SystemExit(
            f"Unsupported or missing MARKET_DATA_PROVIDER '{market_data_provider}' — exiting."
        )

    if news_provider and news_provider.lower() == "alpaca":
        from quant_ai_bot.data_ingestion.news_feed import AlpacaNewsFeed

        news_feed = AlpacaNewsFeed()
    else:
        raise SystemExit(f"Unsupported or missing NEWS_PROVIDER '{news_provider}' — exiting.")

    if trade_broker and trade_broker == "alpaca":
        from quant_ai_bot.execution.broker_client import AlpacaBrokerClient

        broker = AlpacaBrokerClient(paper=paper, dry_run=dry_run)
    else:
        logging.warning(
            f"""No broker configured or unsupported broker {trade_broker}'%s'
              — running in dry-run mode."""
        )
        dry_run = True
        broker = broker = AlpacaBrokerClient(paper=paper, dry_run=dry_run)

    decision_cache: dict[str, CachedTickerDecision] = {}
    telegram = TelegramController()
    telegram.start_polling()
    telegram.send_status(
        f"Mode: {runtime_cfg.mode.upper()} | Tickers: {','.join(t.upper() for t in runtime_cfg.tickers)}"  # noqa: E501
    )

    if args.once:
        run_cycle(
            tickers=runtime_cfg.tickers,
            market_feed=market_feed,
            news_feed=news_feed,
            broker=broker,
            decision_cache=decision_cache,
            strategy_cfg_path=args.strategy_config,
            risk_cfg_path=args.risk_config,
            models_cfg_path=args.models_config,
            bar_minutes=runtime_cfg.bar_minutes,
            notification=telegram,
        )
        return

    try:
        while True:
            cycle_start = time.monotonic()
            run_cycle(
                tickers=runtime_cfg.tickers,
                market_feed=market_feed,
                news_feed=news_feed,
                broker=broker,
                decision_cache=decision_cache,
                strategy_cfg_path=args.strategy_config,
                risk_cfg_path=args.risk_config,
                models_cfg_path=args.models_config,
                bar_minutes=runtime_cfg.bar_minutes,
                notification=telegram,
            )
            elapsed = time.monotonic() - cycle_start
            sleep_for = max(1.0, runtime_cfg.interval_seconds - elapsed)
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        logger.info("Shutdown requested via Ctrl+C — exiting cleanly.")


if __name__ == "__main__":
    main()
