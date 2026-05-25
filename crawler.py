import asyncio
import json
import re
from collections import deque
from datetime import datetime
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from config import DATA_DIR, PAGES_FILE

BASE = "https://canalsalut.gencat.cat"
WA_BASE = "https://web.archive.org/web/2025id_"
# 'id_' removes the Wayback Machine toolbar for cleaner extraction

ALLOWED_PREFIXES = ("/ca/salut-a-z/", "/ca/vida-saludable/", "/ca/sistema-salut/")
EXCLUDED = (
    "/ca/professionals/", "/ca/actualitat/", "/ca/contacte/",
    "/ca/ajuda/", "/ca/detalls/", "/ca/participacio/",
)
SKIP_EXT = (".pdf", ".jpg", ".png", ".gif", ".svg", ".webp", ".mp4", ".mp3", ".zip", ".pdf")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ca,en;q=0.9,es;q=0.8",
}

SEED_URLS = [
    "https://canalsalut.gencat.cat/ca/salut-a-z/",
    "https://canalsalut.gencat.cat/ca/vida-saludable/",
    "https://canalsalut.gencat.cat/ca/sistema-salut/",
    "https://canalsalut.gencat.cat/ca/sistema-salut/rol-ciutadania/que-cal-fer-si/",
    "https://canalsalut.gencat.cat/ca/sistema-salut/prevencio-deteccio-malalties/",
    "https://canalsalut.gencat.cat/ca/sistema-salut/escola-salut-catalana/",
]
# Salut A-Z letter pages
for letter in "abcdefghijklmnopqrstuvxyz":
    SEED_URLS.append(f"https://canalsalut.gencat.cat/ca/salut-a-z/{letter}/")

MAX_PAGES = 200


def _normalise(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/") or "/"
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def _is_allowed(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.netloc and "gencat.cat" not in parsed.netloc and "archive.org" not in parsed.netloc and "web.archive.org" not in parsed.netloc:
        return False
    path = urlparse(url).path.rstrip("/") + "/"
    if not any(path.startswith(p) for p in ALLOWED_PREFIXES):
        return False
    if any(path.startswith(p) for p in EXCLUDED):
        return False
    if any(path.endswith(ext) for ext in SKIP_EXT):
        return False
    if "googtrans" in url:
        return False
    return True


def _get_section(url: str) -> str:
    path = urlparse(url).path
    for prefix in ALLOWED_PREFIXES:
        if path.startswith(prefix):
            return prefix.strip("/").replace("/", "-")
    return "altres"


def _clean_text(soup: BeautifulSoup) -> str:
    for tag in soup.find_all(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()
    for tag in soup.find_all(class_=re.compile(r"(menu|footer|header|nav|breadcrumb|sidebar)", re.I)):
        tag.decompose()
    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id=re.compile(r"(contingut|content|main)", re.I))
        or soup.find("body")
    )
    if not main:
        return ""
    text = main.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _extract_title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    title = soup.find("title")
    return title.get_text(strip=True) if title else ""


def _extract_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("#"):
            continue
        full = urljoin(base_url, href)
        norm = _normalise(full)
        if _is_allowed(norm):
            links.add(norm)
    return list(links)


async def crawl() -> list[dict]:
    seen: set[str] = set()
    pages: list[dict] = []
    queue: deque[str] = deque()
    sem = asyncio.Semaphore(6)

    for seed in SEED_URLS:
        n = _normalise(seed)
        if n not in seen:
            seen.add(n)
            queue.append(n)

    async with httpx.AsyncClient(
        headers=HEADERS,
        limits=httpx.Limits(max_connections=10),
        timeout=httpx.Timeout(25.0),
    ) as client:

        async def process(url: str) -> None:
            if len(pages) >= MAX_PAGES:
                return
            async with sem:
                wa_url = WA_BASE + "/" + url
                try:
                    resp = await client.get(wa_url, follow_redirects=True)
                    resp.raise_for_status()
                except Exception as e:
                    print(f"  ! {urlparse(url).path.rsplit('/', 1)[-1]} ({e})")
                    return

                m = re.search(r'/web/(\d{14})', str(resp.url))
                raw_ts = m.group(1) if m else ""
                snapshot_date = (
                    datetime.strptime(raw_ts, "%Y%m%d%H%M%S").strftime("%Y-%m-%d")
                    if raw_ts
                    else ""
                )

                soup = BeautifulSoup(resp.text, "lxml")
                text = _clean_text(soup)
                if len(text) < 80:
                    return

                title = _extract_title(soup)
                section = _get_section(url)
                pages.append({"url": url, "title": title, "section": section, "text": text, "date": snapshot_date})
                print(f"  {len(pages):>3}/{MAX_PAGES}. {title[:58]}")

                for link in _extract_links(soup, url):
                    n = _normalise(link)
                    if n not in seen:
                        seen.add(n)
                        if len(seen) < MAX_PAGES * 5:
                            queue.append(n)

                await asyncio.sleep(0.5)

        while queue and len(pages) < MAX_PAGES:
            batch = [queue.popleft() for _ in range(min(6, len(queue))) if len(pages) < MAX_PAGES]
            if not batch:
                break
            await asyncio.gather(*[process(url) for url in batch])

    return pages


def main():
    import os
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Iniciant crawling via Wayback Machine (web/2025)...")
    pages = asyncio.run(crawl())
    print(f"\nTotal: {len(pages)} pàgines")

    seen_urls = set()
    unique = []
    for p in pages:
        if p["url"] not in seen_urls:
            seen_urls.add(p["url"])
            unique.append(p)

    with open(PAGES_FILE, "w", encoding="utf-8") as f:
        json.dump(unique, f, ensure_ascii=False, indent=2)
    print(f"Desat a {PAGES_FILE}")

    sections = {}
    for p in unique:
        sections.setdefault(p["section"], 0)
        sections[p["section"]] += 1
    for s, n in sorted(sections.items()):
        print(f"  {s}: {n}")


if __name__ == "__main__":
    main()
