"""Download the evaluation screenshots: openly licensed images from Wikimedia Commons.

Run once:  python tools/get_screenshots.py
Reads:     evaluation/screenshot_titles.txt
Creates:   sample_images/screenshots/*      (not stored in git)
           evaluation/screenshot_credits.csv (file, author, licence, source page)

The search descriptions are in evaluation/screenshots.csv and are written by hand.
"""
import csv
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "sample_images" / "screenshots"
TITLES = ROOT / "evaluation" / "screenshot_titles.txt"
CREDITS = ROOT / "evaluation" / "screenshot_credits.csv"
API = "https://en.wikipedia.org/w/api.php?"
SIZES = (1280, 960, 500, 330)  # thumbnail widths that Wikimedia asks scripts to use
HEADERS = {"User-Agent": "student-project/1.0 (python urllib)"}


def fetch(url):
    """Download a URL, waiting and trying again if the server is busy."""
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40) as reply:
                return reply.read()
        except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
            if attempt == 4:
                raise
            busy = getattr(error, "code", None) == 429  # the server asked us to slow down
            print("  retrying:", error)
            time.sleep(60 if busy else 5)


def plain_text(value):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def thumbnail_url(info):
    """Pick the biggest standard thumbnail that is smaller than the original."""
    width = next(size for size in SIZES if size < info["width"])
    return re.sub(r"/\d+px-", f"/{width}px-", info["thumburl"])


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    titles = [line.strip() for line in TITLES.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for start in range(0, len(titles), 20):
        query = urllib.parse.urlencode({
            "action": "query", "format": "json", "prop": "imageinfo",
            "titles": "|".join("File:" + t for t in titles[start:start + 20]),
            "iiprop": "url|size|extmetadata", "iiurlwidth": 330,
        })
        for page in json.loads(fetch(API + query))["query"]["pages"].values():
            info = page["imageinfo"][0]
            meta = info["extmetadata"]
            url = thumbnail_url(info)
            stem = re.sub(r"[^a-z0-9]+", "_", Path(page["title"][5:]).stem.lower()).strip("_")
            suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
            name = stem + suffix
            if not (FOLDER / name).exists():
                (FOLDER / name).write_bytes(fetch(url))
                time.sleep(6)  # be polite to the server
            rows.append([
                "screenshots/" + name, plain_text(meta.get("Artist", {}).get("value", "see source page")),
                meta["LicenseShortName"]["value"], info["descriptionurl"],
            ])
    with open(CREDITS, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "author", "licence", "source"])
        writer.writerows(sorted(rows))
    print(f"Saved {len(rows)} screenshots")


if __name__ == "__main__":
    main()
