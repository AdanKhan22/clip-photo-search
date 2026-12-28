"""Core of the project: turn images and text into CLIP embeddings and compare them.

CLIP gives an image and a sentence that describe the same thing similar vectors.
So we store one vector per image, turn the search text into a vector, and sort the
images by how close they are to it (cosine similarity).
"""
import os

# Never contact the internet: the model is read from the local "models" folder.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPTokenizerFast

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "clip-vit-base-patch32"
INDEX_FILE = ROOT / "index" / "index.npz"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
BATCH_SIZE = 16
SIZE = 224  # CLIP ViT-B/32 looks at 224 x 224 pixels

# The average colour and spread that CLIP was trained with
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def prepare_image(image, fit="pad"):
    """Make a 224 x 224 input for CLIP.

    fit="crop": CLIP's standard way. Keeps the middle square and cuts off the rest.
    fit="pad":  shrinks the whole image and fills the empty space with black, so the
                left and right sides of a wide screenshot are not lost.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")  # use the photo's rotation
    if fit == "crop":
        image = ImageOps.fit(image, (SIZE, SIZE), Image.Resampling.BICUBIC)
    else:
        image = ImageOps.pad(image, (SIZE, SIZE), Image.Resampling.BICUBIC, color="black")
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    return torch.from_numpy(pixels.transpose(2, 0, 1))  # colour channel first


def normalise(vectors):
    """Give every vector length 1, so a dot product is the cosine similarity."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class ClipEncoder:
    """Loads CLIP once and turns images or text into 512-number vectors."""

    def __init__(self):
        if not (MODEL_DIR / "pytorch_model.bin").exists():
            raise FileNotFoundError("CLIP model not found. Run: python tools/get_model.py")
        self.tokenizer = CLIPTokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = CLIPModel.from_pretrained(
            MODEL_DIR, local_files_only=True, use_safetensors=False
        ).eval()

    @torch.no_grad()
    def encode_images(self, images, fit="pad"):
        batch = torch.stack([prepare_image(image, fit) for image in images])
        hidden = self.model.vision_model(pixel_values=batch).pooler_output
        return normalise(self.model.visual_projection(hidden).numpy())

    @torch.no_grad()
    def encode_texts(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        hidden = self.model.text_model(**tokens).pooler_output
        return normalise(self.model.text_projection(hidden).numpy())


class ImageIndex:
    """The saved list of images and their vectors."""

    def __init__(self):
        self.folder = ""
        self.paths = []       # full path of each image
        self.stamps = []      # "modified time:size", used to notice changed files
        self.vectors = np.zeros((0, 512), dtype=np.float32)

    @classmethod
    def load(cls, file=INDEX_FILE):
        index = cls()
        if Path(file).exists():
            with np.load(file) as data:
                index.folder = str(data["folder"])
                index.paths = data["paths"].tolist()
                index.stamps = data["stamps"].tolist()
                index.vectors = data["vectors"]
        return index

    def save(self, file=INDEX_FILE):
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        # Write to a second file first, so a crash cannot damage the old index
        temporary = file.with_name("new_" + file.name)
        np.savez(temporary, folder=np.array(self.folder), paths=np.array(self.paths, dtype=str),
                 stamps=np.array(self.stamps, dtype=str), vectors=self.vectors)
        temporary.replace(file)

    def search(self, encoder, text, top_k=12):
        """Return the best images as a list of (position, path, score)."""
        if not self.paths:
            return []
        query = encoder.encode_texts([text])[0]
        scores = self.vectors @ query          # cosine similarity with every image
        best = np.argsort(-scores)[:top_k]     # highest score first
        return [(int(i), self.paths[i], float(scores[i])) for i in best]


def build_index(encoder, folder, old=None, fit="pad", progress=None):
    """Index every image in a folder and its subfolders.

    Vectors in the old index are reused when the file has not changed.
    Returns (index, summary).
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")

    known = {}
    if old is not None:
        known = {(p, s): v for p, s, v in zip(old.paths, old.stamps, old.vectors)}

    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in IMAGE_TYPES and f.is_file())
    found, reused, skipped = {}, 0, []
    waiting = []  # images that still have to go through CLIP

    def run_batch():
        vectors = encoder.encode_images([image for _, image in waiting], fit)
        for (key, _), vector in zip(waiting, vectors):
            found[key] = vector
        waiting.clear()

    for number, file in enumerate(files, start=1):
        try:
            info = file.stat()
            key = (str(file), f"{info.st_mtime_ns}:{info.st_size}")
            if key in known:
                found[key] = known[key]
                reused += 1
            else:
                with Image.open(file) as image:
                    image.load()  # read the pixels now, before the file is closed
                    waiting.append((key, image))
        except Exception as error:  # a damaged file should not stop the whole run
            skipped.append(f"{file.name}: {error}")
        if len(waiting) == BATCH_SIZE:
            run_batch()
        if progress:
            progress(number, len(files))
    if waiting:
        run_batch()

    index = ImageIndex()
    index.folder = str(folder)
    keys = sorted(found)
    index.paths = [path for path, _ in keys]
    index.stamps = [stamp for _, stamp in keys]
    if keys:
        index.vectors = np.stack([found[key] for key in keys]).astype(np.float32)
    summary = {"total": len(keys), "new": len(keys) - reused, "reused": reused, "skipped": skipped}
    return index, summary
