#!/usr/bin/env bash
# Scaffold the quant_ai_bot project structure.
# Usage: ./setup_quant_ai_bot.sh [project_dir]   (default: quant_ai_bot)
set -euo pipefail

ROOT="${1:-quant_ai_bot}"
PKG="$ROOT/src/quant_ai_bot"

echo "Creating project at: $ROOT"

# ---------- Directories ----------
mkdir -p \
  "$ROOT/.github/workflows" \
  "$ROOT/configs/strategies" \
  "$ROOT/data/raw" \
  "$ROOT/data/processed" \
  "$ROOT/data/cache" \
  "$ROOT/notebooks" \
  "$PKG/data_ingestion" \
  "$PKG/features" \
  "$PKG/ai_models" \
  "$PKG/strategies" \
  "$PKG/risk" \
  "$PKG/execution" \
  "$PKG/backtest" \
  "$ROOT/tests"

# ---------- Files ----------
touch \
  "$ROOT/.github/workflows/ci.yml" \
  "$ROOT/configs/models.yaml" \
  "$ROOT/configs/risk_limits.yaml" \
  "$ROOT/configs/strategies/hybrid_intraday.yaml" \
  "$ROOT/notebooks/01_intraday_signal_research.ipynb" \
  "$PKG/__init__.py" \
  "$PKG/config.py" \
  "$PKG/schemas.py" \
  "$PKG/data_ingestion/market_feed.py" \
  "$PKG/data_ingestion/news_feed.py" \
  "$PKG/features/intraday_technicals.py" \
  "$PKG/ai_models/model_router.py" \
  "$PKG/ai_models/sentiment_agent.py" \
  "$PKG/ai_models/debate_committee.py" \
  "$PKG/strategies/base.py" \
  "$PKG/strategies/hybrid_daytrade.py" \
  "$PKG/risk/sizing.py" \
  "$PKG/risk/risk_manager.py" \
  "$PKG/execution/broker_client.py" \
  "$PKG/execution/alerts.py" \
  "$PKG/backtest/replay_engine.py" \
  "$PKG/main.py" \
  "$ROOT/tests/test_model_router.py" \
  "$ROOT/tests/test_sizing_and_risk.py" \
  "$ROOT/tests/test_no_lookahead.py" \
  "$ROOT/.pre-commit-config.yaml" \
  "$ROOT/pyproject.toml" \
  "$ROOT/README.md"

# Sub-package __init__.py files
for sub in data_ingestion features ai_models strategies risk execution backtest; do
  touch "$PKG/$sub/__init__.py"
done

# Keep empty data dirs in git while ignoring their contents
for d in raw processed cache; do
  touch "$ROOT/data/$d/.gitkeep"
done

# ---------- .env.example ----------
cat > "$ROOT/.env.example" <<'EOF'
# LLM routing
OPENROUTER_API_KEY=

# Broker (paper first!)
BROKER=alpaca
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
ALPACA_PAPER=true

# Optional data providers
POLYGON_API_KEY=

# Alerts
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
DISCORD_WEBHOOK_URL=

# Model overrides (optional)
# MODEL_TIER1=
# MODEL_TIER2=
EOF

# ---------- .gitignore ----------
cat > "$ROOT/.gitignore" <<'EOF'
# Environment
.env
.venv/
venv/

# Python
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.mypy_cache/
.ruff_cache/
dist/
build/

# Notebooks
.ipynb_checkpoints/

# Local data (keep folder structure only)
data/raw/*
data/processed/*
data/cache/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!data/cache/.gitkeep

# OS / IDE
.DS_Store
.idea/
.vscode/
EOF

echo "Done. Structure:"
if command -v tree >/dev/null 2>&1; then
  tree -a -I '.git' "$ROOT"
else
  find "$ROOT" | sort
fi