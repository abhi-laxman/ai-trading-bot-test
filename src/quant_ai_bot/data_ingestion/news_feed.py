import os
from datetime import UTC, datetime, timedelta

from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest

from quant_ai_bot.config import _load_yaml_cached
from quant_ai_bot.dataclasses import NewsItem, NewsItemConfig
from quant_ai_bot.paths import DEFAULT_NEWS_CONFIG_YAML

# from quant_ai_bot.data_ingestion import
# from dotenv import load_dotenv
# load_dotenv()

CATALYST_KEYWORDS = (
    "earnings",
    "guidance",
    "raises outlook",
    "cuts outlook",
    "fda",
    "approval",
    "sec",
    "acquisition",
    "merger",
    "buyback",
    "halt",
    "resumes",
    "fed",
    "cpi",
    "fomc",
    "lawsuit",
    "ceo",
)


# @dataclass(frozen=True)
# class NewsItem:
#     title: str
#     source: str
#     published_at: datetime
#     url: str = ""

#     def formatted(self, now: datetime | None = None) -> str:
#         ref = now or datetime.now(UTC)
#         pub = (
#             self.published_at if self.published_at.tzinfo else self.published_at.replace(tzinfo=UTC)  # noqa: E501
#         )
#         age_mins = max(0, int((ref - pub.astimezone(UTC)).total_seconds() // 60))
#         src = self.source.strip() or "Wire"
#         return f"[{age_mins}m ago | {src}] {self.title.strip()}"


class AlpacaNewsFeed:
    """Fetches recent ticker-specific and broad market headlines from Alpaca News API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        secret_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("APCA_API_KEY_ID")
        secret = secret_key or os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise OSError("Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY")

        self.client = NewsClient(api_key=key, secret_key=secret)

    def fetch_recent_news(
        self,
        ticker: str,
        *,
        lookback_minutes: int = 180,
        limit: int = 15,
        include_broad_market: bool = True,
    ) -> list[NewsItem]:
        """Pull recent headlines for `ticker` (and optionally SPY/QQQ macro proxies)."""
        symbol = ticker.strip().upper()
        symbols = [symbol]
        if include_broad_market and symbol not in ("SPY", "QQQ"):
            symbols.extend(["SPY", "QQQ"])

        end_dt = datetime.now(UTC)
        start_dt = end_dt - timedelta(minutes=lookback_minutes)

        req = NewsRequest(
            symbols=",".join(symbols),
            start=start_dt,
            end=end_dt,
            limit=limit,
            sort="desc",
            include_content=False,  # Headlines + summaries keep LLM prompts fast and compact
        )
        news_set = self.client.get_news(req)
        raw_articles = news_set.data.get("news", [])

        items: list[NewsItem] = []
        for art in raw_articles:
            headline = getattr(art, "headline", "") or ""
            summary = getattr(art, "summary", "") or ""
            source = getattr(art, "source", "") or "Benzinga"
            created = getattr(art, "created_at", None) or end_dt

            # Append short summary snippet if available and distinct from headline
            full_text = headline.strip()
            if summary.strip() and summary.strip().lower() != full_text.lower():
                full_text = f"{full_text} — {summary.strip()[:180]}"

            if full_text:
                items.append(
                    NewsItem(
                        title=full_text,
                        source=source,
                        published_at=created,
                        url=getattr(art, "url", "") or "",
                    )
                )
        return items


class PersonalNewsFeed:
    """Fetches News from personal sources (e.g., RSS feeds, custom APIs) and summarises them."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        secret_key: str | None = None,
    ) -> None:
        # Placeholder for future personal news feed implementation
        pass


def prepare_headlines(
    items: list[NewsItem],
    *,
    news_config: NewsItemConfig | None = None,
    now: datetime | None = None,
) -> tuple[list[str], bool]:
    """Return (formatted_headlines, breaking_catalyst_flag)."""
    news_config = (
        news_config
        or NewsItemConfig(**_load_yaml_cached(DEFAULT_NEWS_CONFIG_YAML, NewsItemConfig))
        or NewsItemConfig()
    )
    ref = now or datetime.now(UTC)
    cutoff = ref - timedelta(minutes=news_config.max_age_minutes)

    seen_titles: set[str] = set()
    fresh_items: list[NewsItem] = []

    for item in sorted(items, key=lambda x: x.published_at, reverse=True):
        pub = (
            item.published_at if item.published_at.tzinfo else item.published_at.replace(tzinfo=UTC)
        )
        pub_utc = pub.astimezone(UTC)
        if pub_utc < cutoff:
            continue
        norm_key = " ".join(item.title.lower().split())
        if not norm_key or norm_key in seen_titles:
            continue
        seen_titles.add(norm_key)
        fresh_items.append(item)
        if len(fresh_items) >= news_config.max_items:
            break

    formatted = [n.formatted(ref) for n in fresh_items]
    joined_lower = " ".join(h.lower() for h in formatted)
    has_catalyst = any(kw in joined_lower for kw in CATALYST_KEYWORDS)
    return formatted, has_catalyst
