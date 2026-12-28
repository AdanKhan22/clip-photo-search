# Photo and Screenshot Search Using CLIP

Find any image in a folder by describing it in plain words, for example "two girls petting goats" or "a black terminal with green text". Everything runs on your own computer. After the one-time setup it needs no internet, and no image is ever uploaded.

Machine Learning course project, Capital University of Science and Technology.

![Search page](docs/app_photo_search.png)

## How it works

1. **Index:** every image is resized to 224 × 224 and passed through the CLIP image encoder. It returns 512 numbers (an embedding) that describe the image. These are saved in `index/index.npz`.
2. **Search:** the description goes through the CLIP text encoder, which also returns 512 numbers.
3. **Rank:** the program compares the text with every image using cosine similarity and shows the closest images first.

The model is the pretrained `openai/clip-vit-base-patch32`. Nothing was trained in this project.

CLIP normally keeps only the middle square of an image. This project shrinks the whole image and adds black borders, so the sides of a wide screenshot are kept.

## Setup

You need Windows, Python 3.12 and about 2 GB of free space. Run these in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tools/get_model.py
```

The last command downloads the CLIP model once (about 610 MB).

## Use

```powershell
python app.py
```

Open http://127.0.0.1:5000, enter a folder, click **Index folder**, then search. Starting can take a minute because PyTorch is large. Indexing the same folder again only processes new or changed images.

The score next to each result is the cosine similarity. A good match is usually around 0.3, so the order matters more than the number.

## Evaluation

```powershell
python tools/get_photos.py
python tools/get_screenshots.py
python evaluate.py
```

The test set has 200 images: 160 random COCO val2017 photos and 40 software screenshots from Wikimedia Commons. Each image has one description, and all 200 images are searched every time.

- **Photos:** the description is the first caption that a person wrote for the photo in COCO.
- **Screenshots:** the descriptions were written for this project before any search was run.

Results with the settings used in the app:

| Images | Top-1 | Top-5 | Top-10 | MRR |
|---|---|---|---|---|
| All (200) | 73.5% | 96.5% | 98.5% | 0.834 |
| Photos (160) | 70.6% | 95.6% | 98.1% | 0.814 |
| Screenshots (40) | 85.0% | 100.0% | 100.0% | 0.915 |
| Random guess | 0.5% | 2.5% | 5.0% | 0.029 |

Top-k is how often the correct image is in the first k results. MRR is the average of 1 / position of the correct image.

Comparison of settings on all 200 images:

| Setting | Top-1 | Top-5 | Top-10 | MRR |
|---|---|---|---|---|
| Whole image, plain text (used in the app) | 73.5% | 96.5% | 98.5% | 0.834 |
| Middle square, plain text (CLIP default) | 73.5% | 97.0% | 99.0% | 0.838 |
| Whole image, "a photo of ..." | 71.0% | 97.5% | 98.5% | 0.818 |
| Middle square, "a photo of ..." | 72.0% | 97.0% | 99.0% | 0.825 |

The differences between settings are only a few images, so none is clearly better.

On an Intel Core i5-13420H without using the graphics card, indexing 200 images took 12 seconds and one search took 18 ms (median). Times change a little on each run. The full numbers are in `evaluation/results.json` and `evaluation/ranks.csv`.

## Limitations

- The test set is small, and the screenshot descriptions were made for this project.
- CLIP sees a small version of the image, so it cannot read small text in screenshots.
- CLIP was made for English and is weak at counting.
- A search always returns results, even if no image matches.
- Only the last indexed folder is kept.

## Files

| File | Purpose |
|---|---|
| `clip_search.py` | CLIP encoding, index and search |
| `app.py`, `templates/index.html` | Local web page |
| `evaluate.py` | Measures accuracy and time |
| `tests/test_search.py` | Tests, run with the network blocked: `python -m unittest discover tests` |
| `tools/` | Download the model and the sample images |
| `evaluation/` | Descriptions, results and image credits |
| `presentation/` | Project presentation |

## Credits

- CLIP: A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision", ICML 2021.
- Photos: COCO val2017. Licences and Flickr links are in `evaluation/photos.csv`. COCO captions are under CC BY 4.0.
- Screenshots: Wikimedia Commons. Authors and licences are in `evaluation/screenshot_credits.csv`.
