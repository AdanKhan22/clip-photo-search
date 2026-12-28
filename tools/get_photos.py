"""Download the evaluation photos: 160 openly licensed images from COCO val2017.

Run once:  python tools/get_photos.py
Creates:   sample_images/photos/*.jpg      (not stored in git)
           evaluation/photos.csv           (file, query, licence, source link)

The search text for each photo is the first caption a human wrote for it in COCO.
"""
import csv
import io
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHOTO_DIR = ROOT / "sample_images" / "photos"
CSV_FILE = ROOT / "evaluation" / "photos.csv"
ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
NUM_PHOTOS = 160
SEED = 42

# Only licences that allow reuse. The non-commercial and no-derivatives ones are left out.
OPEN_LICENCES = {
    "Attribution License",
    "Attribution-ShareAlike License",
    "No known copyright restrictions",
    "United States Government Work",
}


class WebFile(io.RawIOBase):
    """Lets zipfile read one file inside an online zip without downloading all 241 MB."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as reply:
            self.size = int(reply.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = reply.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def load_captions():
    web_file = io.BufferedReader(WebFile(ZIP_URL), buffer_size=1024 * 1024)
    with zipfile.ZipFile(web_file) as archive:
        return json.loads(archive.read("annotations/captions_val2017.json"))


def download(image):
    target = PHOTO_DIR / image["file_name"]
    if not target.exists():
        with urllib.request.urlopen(image["coco_url"], timeout=60) as reply:
            target.write_bytes(reply.read())


def main():
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    CSV_FILE.parent.mkdir(exist_ok=True)
    data = load_captions()
    licences = {item["id"]: item for item in data["licenses"]}

    first_caption = {}
    for note in sorted(data["annotations"], key=lambda n: n["id"]):
        first_caption.setdefault(note["image_id"], " ".join(note["caption"].split()))

    allowed = [i for i in data["images"] if licences[i["license"]]["name"] in OPEN_LICENCES]
    allowed.sort(key=lambda i: i["id"])
    chosen = random.Random(SEED).sample(allowed, NUM_PHOTOS)
    print(f"{len(allowed)} of {len(data['images'])} photos have an open licence, using {len(chosen)}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(download, chosen))

    with open(CSV_FILE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "query", "licence", "licence_url", "source"])
        for image in sorted(chosen, key=lambda i: i["file_name"]):
            licence = licences[image["license"]]
            writer.writerow([
                "photos/" + image["file_name"], first_caption[image["id"]],
                licence["name"], licence["url"], image["flickr_url"],
            ])
    print("Saved", CSV_FILE)


if __name__ == "__main__":
    main()
