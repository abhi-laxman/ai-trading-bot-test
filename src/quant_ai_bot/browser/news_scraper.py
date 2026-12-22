import json
import re
from urllib.parse import urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup

REQUEST_TIMEOUT = 10
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def news_from_trafilature(url: str) -> dict:

    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        raise RuntimeError(f"Failed to fetch {url}")

    # Structured extraction with metadata
    result_json = trafilatura.extract(
        downloaded,
        url=url,
        output_format="json",
        include_comments=False,
        include_tables=False,
        favor_recall=True,
    )
    return json.loads(result_json) if result_json else {}


def _normalize_for_dedup(text: str) -> str:
    """Normalize punctuation/case so near-duplicate paragraphs still match."""
    text = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"[^\w\s]", "", text)


def news_from_bs4_2(url: str) -> tuple[str, BeautifulSoup | None]:
    """Fetch an article URL and extract deduplicated main story paragraphs."""
    if not url:
        return "", None

    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"[Fetch failed: {exc}]", None

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove non-story containers first
    for tag in soup.find_all(
        ["script", "style", "noscript", "header", "footer", "aside", "nav", "figcaption"]
    ):
        tag.decompose()

    container = soup.find("article") or soup

    seen_exact: set[str] = set()
    seen_norm: set[str] = set()
    paragraphs: list[str] = []

    for p in container.find_all("p"):
        # Skip paragraphs belonging to nested cards/quotes/promos
        # if p.find_parent(["blockquote", "figcaption", "aside", "nav", "form"]):
        #     continue
        nested_article = p.find_parent("article")
        if nested_article is not None and nested_article is not container:
            continue

        cleaned = " ".join(p.get_text().split())
        if len(cleaned) < 40:
            continue

        norm = _normalize_for_dedup(cleaned)
        if cleaned in seen_exact or norm in seen_norm:
            continue

        # Catch truncated/re-wrapped duplicates (e.g., deck/summary vs. first paragraph)
        if any(
            norm in existing or existing in norm for existing in seen_norm if len(existing) >= 80
        ):
            continue

        seen_exact.add(cleaned)
        seen_norm.add(norm)
        paragraphs.append(cleaned)

    return "\n\n".join(paragraphs), soup


def news_from_bs4(url: str) -> tuple[str, BeautifulSoup | None]:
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
    # paragraphs = [
    #     " ".join(p.get_text().split()) for p in container.find_all("p") if len(p.get_text()) >= 40
    # ]
    paragraphs: list[str] = []
    for p in container.find_all("p"):
        cleaned = " ".join(p.get_text().split())
        if len(cleaned) < 40:
            continue

        # Skip if this paragraph overlaps an already-kept one (e.g., nested <p> or duplicate)
        if any(cleaned in existing or existing in cleaned for existing in paragraphs):
            continue

        paragraphs.append(cleaned)

    story_text = "\n\n".join(paragraphs)
    return story_text, soup


def cleaned_link(link: str) -> str:
    """Return a cleaned version of the link (e.g., remove UTM parameters)."""
    parsed = urlparse(link)
    # Remove query parameters like UTM
    cleaned_query = "&".join(
        f"{k}={v}"
        for k, v in (param.split("=") for param in parsed.query.split("&") if "=" in param)
        if not k.lower().startswith("utm_")
    )
    cleaned_url = parsed._replace(query=cleaned_query).geturl()

    if cleaned_url.startswith("https://www.google.com/url?"):
        # Extract the actual URL from Google's redirect
        query_params = dict(param.split("=") for param in parsed.query.split("&") if "=" in param)
        actual_url = query_params.get("url")
        if actual_url:
            return actual_url

    return cleaned_url


def main():
    # url = "https://www.marketbeat.com/instant-alerts/analyst-wall-street-zen-upgrades-atlanticus-nasdaq-atlc-to-strong-buy-2026-12-07/"
    url = "https://www.google.com/url?rct=j&sa=t&url=https://www.morningstar.com/news/business-wire/20261221771436/redwood-trust-inc-announces-the-preliminary-results-of-its-exchange-offer&ct=ga&cd=CAIyGTEwNDVhNjY4ZjQwYWIwMzM6Y2E6ZW46Q0E&usg=AOvVaw21rq_V1gAhJ3PBfQanyK60"

    # print(cleaned_link(url))

    story_text, soup = news_from_bs4(cleaned_link(url))

    with open(r"data/processed/bs4_soupe.txt", "w") as f:
        f.write(story_text)

    # trafilature_data = news_from_trafilature(url)

    # with open(r"data/processed/trafilature.json", "w") as f:
    #     json.dump(trafilature_data, f, indent=4)


if __name__ == "__main__":
    main()
