# Computer Vision Project: catalog mosaics

Final project of the ESMT Computer Vision class: a product detector trained on
German retail flyers (Task 4), rectangular and hexagonal photomosaics built
from the product images (Tasks 1 and 2) and image morphing rendered as
photomosaics (Task 3), plus a
small app that puts it all together.

## 1. Setup

You need [uv](https://docs.astral.sh/uv/) and git. uv installs the right Python
(3.12, pinned in `.python-version`) and every dependency from `uv.lock`.

```bash
# install uv once (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/RubyAnn777/computer_vision.git
cd computer_vision
uv sync
```

All commands below are run from the repository root.

### Data that is not in git

Flyer pages, tile images, photos and model weights are too large (and partly
copyrighted), so git only holds the code, the hand-drawn boxes, the morph
points and the small CSV records. The rest comes as a separate data bundle:

[**Data bundle:** (https://drive.google.com/drive/folders/1Ihu4QJjMr46aJsuU-94UwuwOzO9sLk9o?usp=drive_link)

Unpack it into the repository root so the folders below land in place. Which
parts you need depends on what you want to run:

| Folder | Size | Needed for |
| --- | --- | --- |
| `data/processed/tiles/collections/manual_keep000_w78h90/` | 22 MB | app, mosaic notebooks |
| `data/processed/tiles/collections/auto_c0.58_keep000_w78h90/` | 16 MB | app, mosaic notebooks |
| `data/raw/photos/` | small | app and mosaic notebooks (test photos) |
| `data/interim/morph/` | 3 MB | app (sample morph pairs), morph notebook |
| `runs/detect/s2_final/` | 170 MB | detector notebooks (trained model and its evaluation) |
| `data/interim/pages/annotate/` | 460 MB | detector notebooks, retraining |
| `outputs/morph/` | | morph notebook, section 4 |
| `data/raw/` (flyers) | 630 MB | rerunning the whole pipeline |

Folder names encode settings: `c0.58` = detector confidence threshold,
`keep000` = minimum kept area when fitting a crop to the tile shape (0 = pure
centre crop), `w78h90` = tile size in pixels. In the detector runs, `s1_` and
`s2_` are tuning stages 1 and 2; in `outputs/morph/`, `_s5` is stickiness 5.

## 2. Run the app (start here)

```bash
uv run marimo run apps/mosaic_app.py
```

The app opens in your browser at http://localhost:2718. Pick or upload a
photo and a tile collection to build a mosaic, or pick a sample pair (or upload
two photos and mark points) to render a morph as a mosaic animation.

Needs: the two tile collections, `data/raw/photos/` and `data/interim/morph/`
from the data bundle. Without the photos the app still offers two built-in
scikit-image test images.

## 3. Notebooks

The notebooks are [marimo](https://marimo.io) notebooks (plain `.py` files).
`marimo edit` opens them with code, `marimo run` as a read-only page.

```bash
uv run marimo edit notebooks/detector_evaluation.py
```

| Notebook | What it shows | Needs |
| --- | --- | --- |
| `notebooks/detector_evaluation.py` | Full detector evaluation: tuning, threshold, test and unseen retailers, domain shift | `runs/detect/s2_final/`, annotated pages |
| `notebooks/detector_demo.py` | Short live walkthrough of the detector results | same as above |
| `notebooks/mosaic_tuning.py` | Photomosaic design choices: descriptors, grid size, matching | tile collections, photos |
| `notebooks/hex_decisions.py` | Hexagonal mosaic choices | tile collections, photos |
| `notebooks/morph_decisions.py` | Morphing choices: triangulation, warping, stickiness | `data/interim/morph/`, `outputs/morph/` for section 4 |

The notebooks only read results; the heavy computation (running the network,
rendering videos) happens in the scripts below.

## 4. Pipeline run-through

The full pipeline from raw flyers to morph videos, in order. You do not need
to run it to use the app or the notebooks: the data bundle holds its results.
Steps marked *manual* were done by hand; their results are committed.
Steps 1 and 4 write committed records (page sample and split) that the model
was trained on; leave them as they are.

**Detector (Task 4)**

1. `uv run python scripts/select_annotation_pages.py`
   Draws the pages to annotate from `data/raw/` and writes `data/annotation_sample.csv`.
2. `uv run python scripts/render_annotation_pages.py`
   Renders those pages as PNGs into `data/interim/pages/annotate/`.
3. *Manual:* draw product boxes with `tools/bbox_tool.html` following
   `docs/annotation.md`. Result: `data/annotations/pass1/` (committed).
4. `uv run python scripts/make_split.py`
   Assigns every page to train, val, test or unseen: `data/splits/split.csv`.
5. `uv run python scripts/build_yolo_dataset.py`
   Builds the Ultralytics dataset in `data/processed/yolo/` from the split and the boxes.
6. `uv run python scripts/tune_hyperparams.py --stage 1` then `--stage 2`
   Trains and compares model and image sizes, then training settings, on val.
   The winner is `runs/detect/s2_final/`; the log is in `docs/tuning/`.
   (`scripts/train_yolo.py --name <run>` trains a single run; the COCO-pretrained
   `yolo11n.pt` / `yolo11s.pt` are downloaded by Ultralytics on first use.)
7. `uv run python scripts/tune_threshold.py --run runs/detect/s2_final`
   Picks the confidence threshold on val and writes `threshold.json` into the run.
8. Evaluate the frozen model (after the `frozen-before-test` tag):
   ```bash
   uv run python scripts/evaluate_detector.py --run runs/detect/s2_final --split val
   uv run python scripts/evaluate_detector.py --run runs/detect/s2_final --split test
   uv run python scripts/evaluate_detector.py --run runs/detect/s2_final --split unseen --thresholds 0.30
   ```
   Writes metrics, per-box tables and annotated pages to `runs/detect/s2_final/eval_<split>/`.
9. `uv run python scripts/extract_features.py --run runs/detect/s2_final`
   Saves the network's feature vectors for the domain-shift chapter of the evaluation notebook.

**Annotation consistency (pass 2, D06)**

- Optional: `uv run python scripts/pass2_consistency.py suggest`, then `prepare`
  Writes 10 candidate pages to `data/pass2_pages.csv` and copies their images
  into `data/interim/pages/pass2/`. Skip this when the pages are picked by
  hand; `compare` then uses every file in `data/annotations/pass2/`.
- *Manual:* annotate those pages blind with `tools/bbox_tool.html` into
  `data/annotations/pass2/` (never open `pass1/` meanwhile).
- `uv run python scripts/pass2_consistency.py compare`
  Matches pass 2 against pass 1 (Hungarian, IoU >= 0.5) and writes mean IoU,
  agreement F1 and the unmatched boxes to `docs/pass2/`.

**Tile collections**

10. `uv run python scripts/extract_manual_crops.py`
    Cuts every hand-drawn Müller box into a crop: `data/processed/tiles/manual/raw/`.
11. `uv run python scripts/render_extraction_pages.py`
    Renders the Müller catalogue pages that were never annotated: `data/interim/pages/extract/`.
12. `uv run python scripts/extract_auto_crops.py --run runs/detect/s2_final`
    Runs the detector on those pages and saves every box as a crop: `data/processed/tiles/auto/raw/`.
13. `uv run python scripts/make_review_sheets.py`, then review
    Makes contact sheets of the automatic crops. An AI assistant pre-screened
    the sheets for non-products and every proposed exclusion was checked by
    hand; exclusions are recorded in `data/tile_review.csv` (committed).
14. Build the two final collections (size filter, review, resize, deduplicate):
    ```bash
    uv run python scripts/build_tile_collection.py --collection manual
    uv run python scripts/build_tile_collection.py --collection auto --min-conf 0.58
    ```
    Output: `data/processed/tiles/collections/<name>/`.

**Photomosaics (Tasks 1 and 2)**

- `uv run python scripts/make_mosaics.py`
  Renders the 16 report mosaics listed in `data/mosaics.csv` (4 photos x 2
  collections x rectangular and hexagonal, with Ruby's verdict and reason) at
  the default settings: `outputs/mosaics/*.jpg` and `outputs/mosaics/metrics.csv`
  (tile size, grid, tile use, SSIM, Delta E). The settings were chosen in
  `notebooks/mosaic_tuning.py` and `notebooks/hex_decisions.py`; the app builds
  the same mosaics interactively.

**Morphing (Task 3)**

15. `uv run python scripts/prepare_morph_pairs.py`
    Crops and resizes each photo pair in `data/morph/pairs.csv` to one canvas: `data/interim/morph/`.
16. *Manual:* mark corresponding points with `tools/point_tool.html`.
    Result: `data/morph/<pair>/points.csv` (committed).
17. `uv run python scripts/make_morphs.py`
    Renders every pair as a plain morph and as photomosaic videos and GIFs
    into `outputs/morph/` (`--shape hexagonal` for hexagonal tiles).

## Development checks

```bash
uv run pytest -m "not slow"   # fast tests (drop -m to include the slow ones)
uv run ruff check . && uv run ruff format --check .
uv run ty check
```
