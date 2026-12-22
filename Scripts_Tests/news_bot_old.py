import csv
from datetime import UTC, datetime
from typing import Any

import feedparser
import requests
from bs4 import BeautifulSoup

DEFAULT_RSS_URL = "https://news.yahoo.com/rss"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def fetch_rss_articles(rss_url: str = DEFAULT_RSS_URL, limit: int = 20) -> list[dict[str, Any]]:
    """Parse entries from a Yahoo News RSS feed."""
    feed = feedparser.parse(rss_url, agent=HEADERS["User-Agent"])
    if getattr(feed, "bozo", False) and not feed.entries:
        raise RuntimeError(f"Failed to parse RSS feed: {feed.bozo_exception}")

    articles: list[dict[str, Any]] = []
    for entry in feed.entries[:limit]:
        articles.append(
            {
                "title": entry.get("title", "").strip(),
                "link": entry.get("link", "").strip(),
                "published": entry.get("published", "").strip(),
                "summary": BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(
                    " ", strip=True
                ),
                "scraped_at": datetime.now(UTC).isoformat(),
            }
        )
    return articles


def fetch_article_body(url: str, timeout: int = 10) -> str:
    """Best-effort extraction of article paragraphs from a story page."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        return f"[Fetch error: {exc}]"

    soup = BeautifulSoup(response.text, "html.parser")
    # Yahoo article bodies typically live inside an <article> tag; fall back to all <p> tags.
    container = soup.find("article") or soup
    paragraphs = [
        p.get_text(" ", strip=True)
        for p in container.find_all("p")
        if len(p.get_text(strip=True)) > 40
    ]
    return "\n\n".join(paragraphs) if paragraphs else "[No body text extracted]"


def save_to_csv(
    articles: list[dict[str, Any]], filename: str = "data/processed/yahoo_news.csv"
) -> None:
    """Write extracted articles to a CSV file."""
    if not articles:
        print("No articles to save.")
        return

    fieldnames = ["title", "published", "link", "summary", "body", "scraped_at"]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(articles)


if __name__ == "__main__":
    items = fetch_rss_articles(limit=10)
    for item in items:
        item["body"] = fetch_article_body(item["link"])

    save_to_csv(items)
    print(f"Saved {len(items)} articles to yahoo_news.csv")
