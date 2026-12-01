from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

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


def prepare_headlines(
    items: list[NewsItem],
    *,
    now: datetime | None = None,
    max_age_minutes: int = 180,
    max_items: int = 8,
) -> tuple[list[str], bool]:
    """Return (formatted_headlines, breaking_catalyst_flag)."""
    ref = now or datetime.now(UTC)
    cutoff = ref - timedelta(minutes=max_age_minutes)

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
        if len(fresh_items) >= max_items:
            break

    formatted = [n.formatted(ref) for n in fresh_items]
    joined_lower = " ".join(h.lower() for h in formatted)
    has_catalyst = any(kw in joined_lower for kw in CATALYST_KEYWORDS)
    return formatted, has_catalyst
