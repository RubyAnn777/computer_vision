r"""Blind pass 2: pick and prepare the pages, then compare with pass 1 (D06, D10).

Three steps, run in order.

Steps 1 and 2 are optional when the pages are picked by hand: ``compare``
then uses ``data/pass2_pages.csv`` if it exists, otherwise every box file in
``data/annotations/pass2/``.

1. ``suggest``: writes ``data/pass2_pages.csv`` with 10 candidate pages from
   all four retailers (Müller 4, the others 2 each), spread over sparse and
   crowded pages by their pass-1 box count, seeded. Edit the file if you want
   other pages; it must exist before pass 2 starts (D10). Refuses to
   overwrite an existing list.
2. ``prepare``: copies only those page images into
   ``data/interim/pages/pass2/`` (no box files next to them) and creates the
   empty ``data/annotations/pass2/``. It prints the pages in a shuffled order
   to annotate in (L41). In ``tools/bbox_tool.html`` choose the pass2 image
   folder and the ``pass2`` annotation folder, never ``pass1``.
3. ``compare``: after annotating, matches pass 2 against pass 1 per page
   (Hungarian on 1 - IoU, pairs kept from IoU 0.5) and writes

   - ``docs/pass2/consistency.csv``: one row per page plus an ``ALL`` row
     (boxes per pass, matched pairs, mean IoU, agreement F1);
   - ``docs/pass2/unmatched.csv``: every box found in only one pass;
   - ``docs/pass2/<page_id>.jpg``: the page with matched pass-1 boxes in
     green, unmatched pass-1 boxes in red and unmatched pass-2 boxes in blue,
     for the report's visual examples.

Pass 2 never changes pass 1 and is never used for training or evaluation.

Usage::

    uv run python scripts/pass2_consistency.py suggest
    uv run python scripts/pass2_consistency.py prepare
    uv run python scripts/pass2_consistency.py compare
"""

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from computer_vision.data.yolo import Box, read_boxes
from computer_vision.detection.threshold import BoxF
from computer_vision.evaluation.consistency import PageAgreement, match_pages, pooled

PASS1 = Path("data/annotations/pass1")
PASS2 = Path("data/annotations/pass2")
IMAGES = Path("data/interim/pages/annotate")
PASS2_IMAGES = Path("data/interim/pages/pass2")
PAGES = Path("data/pass2_pages.csv")
OUT = Path("docs/pass2")
PER_RETAILER = {"mueller": 4, "aldi-sued": 2, "kaufland": 2, "penny": 2}
SEED = 2027


def read_page_list(from_files: bool = False) -> list[str]:
    """Return the pass-2 pages and check every page has a pass-1 file.

    The list is ``data/pass2_pages.csv``. With ``from_files`` and no list,
    the pages are the box files already in ``data/annotations/pass2/`` (for
    pages picked by hand without the ``suggest`` step).
    """
    if PAGES.is_file():
        with PAGES.open(newline="", encoding="utf-8") as handle:
            pages = [row["page_id"].strip() for row in csv.DictReader(handle)]
        pages = [p for p in pages if p]
    elif from_files:
        pages = sorted(f.stem for f in PASS2.glob("*.txt"))
        print(f"no {PAGES}: using the {len(pages)} pages found in {PASS2}/")
    else:
        raise FileNotFoundError(f"{PAGES} missing: run the 'suggest' step first")
    if not pages:
        raise ValueError("no pass-2 pages")
    if len(set(pages)) != len(pages):
        raise ValueError(f"{PAGES} lists a page twice")
    for page in pages:
        if not (PASS1 / f"{page}.txt").is_file():
            raise FileNotFoundError(f"{page} has no pass-1 file in {PASS1}")
    retailers = {page.split("_")[0] for page in pages}
    if len(pages) < 10 or retailers != set(PER_RETAILER):
        print(
            f"note: {len(pages)} pages from {', '.join(sorted(retailers))}; "
            "the plan is 10 pages from all four retailers (D10)"
        )
    return pages


def suggest() -> None:
    """Write a seeded candidate list spread over retailers and box counts."""
    if PAGES.exists():
        raise FileExistsError(f"{PAGES} exists; edit it or delete it first")
    if any(PASS2.glob("*.txt")):
        raise FileExistsError(
            f"{PASS2}/ already has boxes: pass 2 has started with hand-picked "
            f"pages, so write those page ids into {PAGES} instead"
        )
    rng = np.random.default_rng(SEED)
    rows = []
    for retailer, k in PER_RETAILER.items():
        files = sorted(PASS1.glob(f"{retailer}_*.txt"))
        counts = sorted((len(read_boxes(f)), f.stem) for f in files)
        if len(counts) < k:
            raise ValueError(f"only {len(counts)} pass-1 pages for {retailer}")
        # One page from each of k equal slices of the box-count ranking
        for part in np.array_split(np.arange(len(counts)), k):
            n_boxes, page = counts[int(rng.choice(part))]
            rows.append({"page_id": page, "boxes_pass1": n_boxes})
    with PAGES.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["page_id", "boxes_pass1"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} pages to {PAGES}:")
    for row in rows:
        print(f"  {row['page_id']} ({row['boxes_pass1']} boxes in pass 1)")


def prepare() -> None:
    """Copy the listed page images into their own folder and print an order."""
    pages = read_page_list()
    PASS2_IMAGES.mkdir(parents=True, exist_ok=True)
    PASS2.mkdir(parents=True, exist_ok=True)
    for page in pages:
        source = IMAGES / f"{page}.png"
        if not source.is_file():
            raise FileNotFoundError(f"{source} missing: render the pages first")
        shutil.copy2(source, PASS2_IMAGES / source.name)
    order = np.random.default_rng(SEED).permutation(len(pages))
    print(f"copied {len(pages)} pages to {PASS2_IMAGES}; annotate in this order:")
    for i, j in enumerate(order, start=1):
        print(f"  {i:2d}. {pages[j]}")
    print(f"Save the boxes to {PASS2}/ and do not open {PASS1}/ meanwhile.")


def as_float(boxes: list[Box]) -> list[BoxF]:
    """Convert integer pixel boxes to the float boxes the matcher takes."""
    return [(float(a), float(b), float(c), float(d)) for a, b, c, d in boxes]


def draw(
    page: str, first: list[Box], second: list[Box], agreement: PageAgreement
) -> None:
    """Save the page with matched and unmatched boxes drawn."""
    image = cv2.imread(str(IMAGES / f"{page}.png"), cv2.IMREAD_COLOR)
    if image is None:
        return
    unmatched_first = set(agreement.unmatched_first)
    for i, (x0, y0, x1, y1) in enumerate(first):
        colour = (0, 0, 220) if i in unmatched_first else (0, 170, 0)
        cv2.rectangle(image, (x0, y0), (x1, y1), colour, 4)
    for j in agreement.unmatched_second:
        x0, y0, x1, y1 = second[j]
        cv2.rectangle(image, (x0, y0), (x1, y1), (220, 90, 0), 4)
    scale = 1600 / image.shape[0]
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / f"{page}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])


def compare() -> None:
    """Match pass 2 against pass 1 and write the tables and pictures."""
    pages = read_page_list(from_files=True)
    missing = [p for p in pages if not (PASS2 / f"{p}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"no pass-2 file yet for: {', '.join(missing)}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, unmatched, agreements = [], [], []
    for page in pages:
        first = read_boxes(PASS1 / f"{page}.txt")
        second = read_boxes(PASS2 / f"{page}.txt")
        agreement = match_pages(as_float(first), as_float(second))
        agreements.append(agreement)
        rows.append(
            {
                "page_id": page,
                "boxes_pass1": agreement.n_first,
                "boxes_pass2": agreement.n_second,
                "matched": agreement.n_matched,
                "mean_iou": round(agreement.mean_iou, 3),
                "agreement_f1": round(agreement.f1, 3),
            }
        )
        for name, boxes, indices in (
            ("pass1", first, agreement.unmatched_first),
            ("pass2", second, agreement.unmatched_second),
        ):
            for i in indices:
                x0, y0, x1, y1 = boxes[i]
                unmatched.append(
                    {
                        "page_id": page,
                        "only_in": name,
                        "xmin": x0,
                        "ymin": y0,
                        "xmax": x1,
                        "ymax": y1,
                        "rule": "",  # fill in: the policy rule the case hinges on
                    }
                )
        draw(page, first, second, agreement)
    total = pooled(agreements)
    rows.append(
        {
            "page_id": "ALL",
            "boxes_pass1": total["boxes_pass1"],
            "boxes_pass2": total["boxes_pass2"],
            "matched": total["matched"],
            "mean_iou": round(total["mean_iou"], 3),
            "agreement_f1": round(total["agreement_f1"], 3),
        }
    )
    with (OUT / "consistency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = ["page_id", "only_in", "xmin", "ymin", "xmax", "ymax", "rule"]
    with (OUT / "unmatched.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(unmatched)
    print(
        f"{total['pages']} pages, {total['boxes_pass1']} boxes in pass 1 and "
        f"{total['boxes_pass2']} in pass 2, {total['matched']} matched at IoU >= 0.5"
    )
    print(
        f"mean IoU {total['mean_iou']:.3f} (median {total['median_iou']:.3f}, "
        f"{total['share_iou_075']:.0%} of pairs at IoU >= 0.75), "
        f"agreement F1 {total['agreement_f1']:.3f}, {len(unmatched)} unmatched boxes"
    )
    print(f"wrote {OUT}/consistency.csv, unmatched.csv and one picture per page")


def main() -> None:
    """Run the chosen step."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["suggest", "prepare", "compare"])
    step = parser.parse_args().step
    {"suggest": suggest, "prepare": prepare, "compare": compare}[step]()


if __name__ == "__main__":
    main()
