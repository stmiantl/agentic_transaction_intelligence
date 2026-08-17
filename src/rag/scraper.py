"""Scrape the FinCEN Financial Trend Analyses page for report links.

Discovers PDF report URLs and metadata from the listing page at
https://www.fincen.gov/resources/financial-trend-analyses.

Only follows depth-1 links (PDFs linked directly from the listing page).
Does NOT crawl the entire FinCEN site.
"""

import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

FINCEN_LISTING_URL = "https://www.fincen.gov/resources/financial-trend-analyses"
FINCEN_BASE_URL = "https://www.fincen.gov"


@dataclass
class ReportMetadata:
    """Metadata for a single FinCEN report discovered by the scraper."""

    title: str
    url: str
    topic: str
    date: str = ""
    content_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "topic": self.topic,
            "date": self.date,
            "content_hash": self.content_hash,
        }


def _extract_date(text: str) -> str:
    """Extract a date string from parenthesized text like '(March 30, 2023)'."""
    match = re.search(r"\(([A-Z][a-z]+ \d{1,2},? \d{4})\)", text)
    if match:
        return match.group(1)
    return ""


def _is_spanish(title: str, url: str) -> bool:
    """Heuristic to skip Spanish-language translations."""
    lower = title.lower()
    return (
        "spanish" in lower
        or "español" in lower
        or "_esp" in url.lower()
        or "_spanish" in url.lower()
    )


def scrape_fincen_reports(html: str) -> list[ReportMetadata]:
    """Parse the FinCEN Financial Trend Analyses HTML and extract report metadata.

    Parameters
    ----------
    html : str
        Raw HTML of the listing page.

    Returns
    -------
    list[ReportMetadata]
        One entry per English-language PDF report found on the page.
    """
    soup = BeautifulSoup(html, "html.parser")
    reports: list[ReportMetadata] = []
    seen_urls: set[str] = set()

    # The page has an article with a body field containing the report list
    body = soup.find("div", class_="field--name-body")
    if body is None:
        # Fallback: search entire page
        body = soup

    current_topic = "Unknown"

    for element in body.descendants:
        # Track the current topic heading
        if element.name == "strong":
            topic_text = element.get_text(strip=True)
            if topic_text and not topic_text.startswith("("):
                current_topic = topic_text

        # Find PDF links
        if element.name == "a":
            href = element.get("href", "")
            if not href:
                continue

            # Resolve relative URLs
            if href.startswith("/"):
                href = urljoin(FINCEN_BASE_URL, href)

            # Only process PDF links
            if not href.lower().endswith(".pdf"):
                continue

            # Skip duplicates
            if href in seen_urls:
                continue
            seen_urls.add(href)

            # Get link text as title
            title = element.get_text(strip=True)
            if not title:
                title = href.split("/")[-1].replace(".pdf", "").replace("_", " ")

            # Skip Spanish translations
            if _is_spanish(title, href):
                continue

            # Try to extract date from surrounding text
            parent_text = ""
            if element.parent:
                parent_text = element.parent.get_text()
            date = _extract_date(parent_text)

            reports.append(ReportMetadata(
                title=title,
                url=href,
                topic=current_topic,
                date=date,
            ))

    logger.info("Discovered %d FinCEN reports", len(reports))
    return reports
