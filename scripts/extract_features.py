"""Save page and product feature vectors of the frozen detector (run once).

Chapter 7 of the evaluation notebook measures domain shift inside the
network. This script computes the vectors once, so the notebook only reads
them. It runs the frozen ``best.pt`` on every page of every split (train,
val, test, unseen), keeps the outputs of the backbone and neck layers listed
in ``src/computer_vision/evaluation/features.py``, and writes

- ``<run>/analysis/features.npz``: page vectors and one vector per
  hand-drawn box, for both layer sets;
- ``<run>/analysis/features.json``: what was computed from what (weights
  hash, git commit, layers, input size).

Nothing here is used to choose a setting: the model and threshold are frozen
before this runs, and the vectors only describe the pages.

Usage::

    uv run python scripts/extract_features.py --run runs/detect/s2_final
"""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from computer_vision.data.yolo import read_boxes
from computer_vision.detection.run_info import git_state, sha256_of
from computer_vision.evaluation.features import (
    LAYERS,
    STRIDES,
    FeatureTap,
    box_means,
    letterbox,
    map_boxes,
    masked_mean,
    to_tensor,
)

SPLIT = Path("data/splits/split.csv")
IMAGES = Path("data/interim/pages/annotate")
BOXES = Path("data/annotations/pass1")


def main() -> None:
    """Compute and save the feature vectors."""
    parser = argparse.ArgumentParser(description="Save detector feature vectors.")
    parser.add_argument("--run", type=Path, required=True, help="frozen run folder")
    args = parser.parse_args()

    weights = args.run / "weights" / "best.pt"
    imgsz = json.loads((args.run / "run_info.json").read_text())["settings"]["imgsz"]
    network = YOLO(str(weights)).model
    if not isinstance(network, torch.nn.Module):
        raise TypeError(f"{weights} did not load a torch model")
    network.eval().float()
    layers = network.model  # the nn.Sequential of YOLO blocks
    if not isinstance(layers, torch.nn.Sequential):
        raise TypeError("unexpected model layout: no nn.Sequential of blocks")
    indices = sorted({i for group in LAYERS.values() for i in group})
    tap = FeatureTap(layers, indices)

    pages = pd.read_csv(SPLIT, dtype=str).sort_values("page_id")
    page_vectors: dict[str, list[np.ndarray]] = {k: [] for k in LAYERS}
    box_vectors: dict[str, list[np.ndarray]] = {k: [] for k in LAYERS}
    box_pages: list[str] = []
    box_index: list[int] = []
    with torch.no_grad():
        for page_id in pages["page_id"]:
            image = cv2.imread(str(IMAGES / f"{page_id}.png"), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(IMAGES / f"{page_id}.png")
            padded, box = letterbox(image, imgsz)
            network(to_tensor(padded))
            truths = np.array(read_boxes(BOXES / f"{page_id}.txt"), dtype=float)
            mapped = map_boxes(truths, box)
            for name, group in LAYERS.items():
                page_vectors[name].append(
                    torch.cat(
                        [masked_mean(tap.outputs[i], box, STRIDES[i]) for i in group]
                    ).numpy()
                )
                box_vectors[name].append(
                    torch.cat(
                        [box_means(tap.outputs[i], mapped, STRIDES[i]) for i in group],
                        dim=1,
                    ).numpy()
                )
            box_pages += [page_id] * len(truths)
            box_index += list(range(len(truths)))
    tap.close()

    out = args.run / "analysis"
    out.mkdir(exist_ok=True)
    arrays: dict[str, Any] = {
        "page_ids": pages["page_id"].to_numpy(dtype=str),
        "box_page_ids": np.array(box_pages, dtype=str),
        "box_truth_index": np.array(box_index),
        **{f"page_{k}": np.stack(v) for k, v in page_vectors.items()},
        **{f"box_{k}": np.concatenate(v) for k, v in box_vectors.items()},
    }
    np.savez_compressed(out / "features.npz", **arrays)
    record = {
        "weights": str(weights),
        "weights_sha256": sha256_of(weights),
        "git": git_state(Path()),
        "imgsz": imgsz,
        "layers": LAYERS,
        "strides": STRIDES,
        "pages": len(pages),
        "boxes": len(box_pages),
        "device": "cpu",
    }
    (out / "features.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{len(pages)} pages, {len(box_pages)} boxes -> {out / 'features.npz'}")


if __name__ == "__main__":
    main()
