import csv
import time
from datetime import UTC, datetime
from urllib.parse import urlparse

import feedparser
import requests
import yaml
from bs4 import BeautifulSoup

YAML_FILE = "configs/news_letter_rss.yaml"
OUTPUT_CSV = "data/processed/news_articles.csv"
FETCH_FULL_STORY = True  # Set to False if you only want RSS headline + description
REQUEST_TIMEOUT = 15
POLITE_DELAY_SECONDS = 1.0  # Small delay between article fetches to avoid rate limits

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def load_feeds_from_yaml(yaml_path: str) -> list[tuple[str, str]]:
    """Return a list of (source_name, feed_url) pairs from a YAML mapping of lists."""
    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    feeds: list[tuple[str, str]] = []
    for source_name, urls in data.items():
        if isinstance(urls, list):
            for url in urls:
                if url:
                    feeds.append((str(source_name), str(url).strip()))
    return feeds


def clean_text(text: str) -> str:
    """Normalize whitespace and strip HTML tags if present."""
    if not text:
        return ""
    soup = BeautifulSoup(text, "html.parser")
    return " ".join(soup.get_text(separator=" ").split())


def extract_author(entry: dict, soup: BeautifulSoup | None) -> str:
    """Try RSS entry fields first, then HTML meta tags."""
    if entry.get("author"):
        return clean_text(entry["author"])

    authors = entry.get("authors")
    if isinstance(authors, list) and authors:
        names = [a.get("name", "").strip() for a in authors if a.get("name")]
        if names:
            return ", ".join(names)

    if soup:
        for attr_name, attr_val in [
            ("name", "author"),
            ("property", "article:author"),
            ("name", "parsely-author"),
        ]:
            tag = soup.find("meta", attrs={attr_name: attr_val})
            if tag and tag.get("content"):
                return clean_text(tag["content"])

    return ""


def extract_full_story(url: str) -> tuple[str, BeautifulSoup | None]:
    """Fetch an article URL and extract main story paragraphs."""
    if not url:
        return "", None

    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"[Fetch failed: {exc}]", None

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove script/style/nav/footer elements before reading article body
    for tag in soup(["script", "style", "noscript", "header", "footer", "aside", "nav"]):
        tag.decompose()

    # Target <article> if present, otherwise fall back to page paragraphs
    container = soup.find("article") or soup
    paragraphs = [
        " ".join(p.get_text().split())
        for p in container.find_all("p")
        if len(p.get_text(strip=True)) >= 40
    ]

    story_text = "\n\n".join(paragraphs)
    return story_text, soup


def parse_published_date(entry: dict) -> str:
    """Return ISO-8601 UTC timestamp if parsed, otherwise raw published string."""
    published_parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if published_parsed:
        dt = datetime(*published_parsed[:6], tzinfo=UTC)
        return dt.isoformat()
    return clean_text(entry.get("published") or entry.get("updated") or "")


def collect_news(feeds: list[tuple[str, str]], fetch_story: bool = True) -> list[dict]:
    rows: list[dict] = []
    seen_links: set[str] = set()

    for source_name, feed_url in feeds:
        print(f"Fetching feed [{source_name}]: {feed_url}")
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.text)
        except requests.RequestException as exc:
            print(f"  ! Failed to load RSS feed {feed_url}: {exc}")
            continue

        for entry in parsed.entries:
            link = (entry.get("link") or "").strip()
            if not link or link in seen_links:
                continue
            seen_links.add(link)

            headline = clean_text(entry.get("title", ""))
            description = clean_text(entry.get("summary") or entry.get("description") or "")
            published = parse_published_date(entry)

            story_text = ""
            soup = None
            if fetch_story:
                story_text, soup = extract_full_story(link)
                time.sleep(POLITE_DELAY_SECONDS)

            author = extract_author(entry, soup)
            domain = urlparse(link).netloc

            rows.append(
                {
                    "source": source_name,
                    "domain": domain,
                    "headline": headline,
                    "description": description,
                    "author": author,
                    "published_at": published,
                    "url": link,
                    "full_story": story_text,
                }
            )

    return rows


def save_to_csv(rows: list[dict], output_path: str) -> None:
    fieldnames = [
        "source",
        "domain",
        "headline",
        "description",
        "author",
        "published_at",
        "url",
        "full_story",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    feeds = load_feeds_from_yaml(YAML_FILE)
    if not feeds:
        print(f"No feed URLs found in {YAML_FILE}.")
        return

    articles = collect_news(feeds, fetch_story=FETCH_FULL_STORY)
    save_to_csv(articles, OUTPUT_CSV)
    print(f"Saved {len(articles)} articles to {OUTPUT_CSV}.")


if __name__ == "__main__":
    main()
