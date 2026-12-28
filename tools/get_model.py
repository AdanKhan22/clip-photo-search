"""Download the CLIP model once (about 610 MB). After this the project works offline.

Run:  python tools/get_model.py
"""
import hashlib
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "models" / "clip-vit-base-patch32"
SOURCE = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.json", "merges.txt", "pytorch_model.bin"]
MODEL_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = FOLDER / name
        if target.exists():
            print("Already here:", name)
            continue
        print("Downloading:", name)
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(SOURCE + name, partial)
        partial.replace(target)

    with open(FOLDER / "pytorch_model.bin", "rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if checksum != MODEL_SHA256:
        raise SystemExit("The model file is damaged. Delete it and run this again.")
    print("Model is ready.")


if __name__ == "__main__":
    main()
