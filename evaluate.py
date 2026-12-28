"""Measure how well the search works on the labelled sample images.

Run:      python evaluate.py
Reads:    evaluation/photos.csv and evaluation/screenshots.csv (image + its description)
Creates:  evaluation/results.json and evaluation/ranks.csv

Every description has exactly one correct image. We search all images with it and
note the position (rank) of the correct one. Rank 1 means it was the first result.
"""
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from clip_search import BATCH_SIZE, ROOT, ClipEncoder

IMAGES = ROOT / "sample_images"
EVALUATION = ROOT / "evaluation"
WORDINGS = {"plain": "{}", "photo": "a photo of {}"}


def read_labels():
    rows = []
    for name in ("photos", "screenshots"):
        with open(EVALUATION / f"{name}.csv", newline="", encoding="utf-8") as handle:
            rows += [(name, row["file"], row["query"]) for row in csv.DictReader(handle)]
    return rows


def scores_from_ranks(ranks):
    ranks = np.array(ranks)
    return {
        "queries": len(ranks),
        "top1": round(float(np.mean(ranks <= 1)), 4),    # correct image is the first result
        "top5": round(float(np.mean(ranks <= 5)), 4),    # correct image is in the first 5
        "top10": round(float(np.mean(ranks <= 10)), 4),  # correct image is in the first 10
        "mrr": round(float(np.mean(1 / ranks)), 4),      # mean reciprocal rank
    }


def random_guess(total):
    """Expected scores if the images were put in a random order."""
    return {"top1": 1 / total, "top5": 5 / total, "top10": 10 / total,
            "mrr": round(float(np.mean(1 / np.arange(1, total + 1))), 4)}


def encode_folder(encoder, files, fit):
    vectors = []
    for start in range(0, len(files), BATCH_SIZE):
        images = [Image.open(IMAGES / f) for f in files[start:start + BATCH_SIZE]]
        vectors.append(encoder.encode_images(images, fit))
        for image in images:
            image.close()
    return np.concatenate(vectors)


def main():
    labels = read_labels()
    groups = np.array([g for g, _, _ in labels])
    files = [f for _, f, _ in labels]
    queries = [q for _, _, q in labels]
    encoder = ClipEncoder()
    encode_folder(encoder, files[:BATCH_SIZE], "pad")  # warm-up, not timed

    results = {"images": len(files), "random_guess": random_guess(len(files)), "settings": {}, "index_seconds": {}}
    all_ranks = {}
    for fit in ("crop", "pad"):
        start = time.perf_counter()
        image_vectors = encode_folder(encoder, files, fit)
        results["index_seconds"][fit] = round(time.perf_counter() - start, 2)

        for wording, pattern in WORDINGS.items():
            text_vectors = encoder.encode_texts([pattern.format(q) for q in queries])
            scores = text_vectors @ image_vectors.T
            correct = scores.diagonal()[:, None]
            ranks = (scores > correct).sum(axis=1) + 1  # images that beat the correct one, plus 1
            name = f"{fit}+{wording}"
            all_ranks[name] = ranks
            results["settings"][name] = {
                "all": scores_from_ranks(ranks),
                "photos": scores_from_ranks(ranks[groups == "photos"]),
                "screenshots": scores_from_ranks(ranks[groups == "screenshots"]),
            }

    # Time one complete search: text to vector, compare with all images, sort
    times = []
    for query in queries:
        start = time.perf_counter()
        np.argsort(-(image_vectors @ encoder.encode_texts([query])[0]))
        times.append((time.perf_counter() - start) * 1000)
    results["search_ms"] = {"median": round(float(np.median(times)), 1),
                            "slowest_5_percent": round(float(np.percentile(times, 95)), 1)}
    results["computer"] = {"processor": platform.processor(), "threads": torch.get_num_threads(),
                           "device": "cpu", "torch": torch.__version__}

    (EVALUATION / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(EVALUATION / "ranks.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "file", "query", *all_ranks])
        for i, label in enumerate(labels):
            writer.writerow([*label, *(int(r[i]) for r in all_ranks.values())])

    for name, value in results["settings"].items():
        for group, s in value.items():
            print(f"{name:11} {group:12} top1 {s['top1']:.1%}  top5 {s['top5']:.1%}  top10 {s['top10']:.1%}  MRR {s['mrr']:.3f}")
    print("Index seconds:", results["index_seconds"], " Search ms:", results["search_ms"])


if __name__ == "__main__":
    main()
