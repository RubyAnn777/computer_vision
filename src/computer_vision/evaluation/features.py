"""Read feature vectors out of the frozen YOLO11 detector.

A page goes through the network in the same form as at evaluation: resized
so the long side is 1280 px, then padded to a multiple of 32 (Ultralytics'
``LetterBox`` with ``auto=True``). Forward hooks keep the output of chosen
layers. Two kinds of vectors are taken:

- a **page vector**: the average of a feature map over the page area (the
  padding is left out);
- a **product vector**: the average of a feature map inside one hand-drawn
  box, computed with RoIAlign (He et al., 2017), which samples the map
  bilinearly so even boxes smaller than one feature cell get a value.

Two layer sets are used, and the difference between them matters:

- ``backbone``: layers 4, 6 and 9 (strides 8, 16 and 32). With ``freeze=10``
  these layers were never updated during fine-tuning, so they carry the
  COCO-pretrained representation and are *unbiased* with respect to our
  training pages: a training product is not artificially "familiar".
- ``neck``: layers 16, 19 and 22, the three maps the detection head reads.
  They were fine-tuned on the training pages, so they show what the head
  sees, but training products sit closer to each other than new ones would
  even without any domain shift.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import roi_align

LAYERS = {
    "backbone": (4, 6, 9),
    "neck": (16, 19, 22),
}
STRIDES = {4: 8, 6: 16, 9: 32, 16: 8, 19: 16, 22: 32}
PAD_VALUE = 114  # Ultralytics' grey


@dataclass(frozen=True)
class Letterbox:
    """How a page was resized and padded for the network."""

    scale: float
    left: int
    top: int
    width: int  # resized page width, without padding
    height: int


def letterbox(
    image_bgr: np.ndarray, size: int = 1280, stride: int = 32
) -> tuple[np.ndarray, Letterbox]:
    """Resize and pad a page as Ultralytics does for rectangular inference.

    The long side becomes ``size``; each side is then padded to the next
    multiple of ``stride``, half on each side.
    """
    h, w = image_bgr.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = round(w * scale), round(h * scale)
    pad_w = (size - new_w) % stride
    pad_h = (size - new_h) % stride
    left, top = round(pad_w / 2 - 0.1), round(pad_h / 2 - 0.1)
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        pad_h - top,
        left,
        pad_w - left,
        cv2.BORDER_CONSTANT,
        value=(PAD_VALUE, PAD_VALUE, PAD_VALUE),
    )
    return padded, Letterbox(scale, left, top, new_w, new_h)


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """Convert an HxWx3 BGR uint8 image into a 1x3xHxW RGB float tensor in [0, 1]."""
    rgb = image_bgr[:, :, ::-1].transpose(2, 0, 1).copy()
    return torch.from_numpy(rgb).float().div(255.0).unsqueeze(0)


def map_boxes(boxes: np.ndarray, box: Letterbox) -> np.ndarray:
    """Map page-pixel boxes into the coordinates of the letterboxed input."""
    mapped = np.asarray(boxes, dtype=float) * box.scale
    mapped[:, [0, 2]] += box.left
    mapped[:, [1, 3]] += box.top
    return mapped


def masked_mean(feature: torch.Tensor, box: Letterbox, stride: int) -> torch.Tensor:
    """Average a 1xCxHxW feature map over the page area, leaving out padding."""
    x0, y0 = box.left // stride, box.top // stride
    x1 = -(-(box.left + box.width) // stride)  # ceiling division
    y1 = -(-(box.top + box.height) // stride)
    return feature[0, :, y0:y1, x0:x1].mean(dim=(1, 2))


def box_means(feature: torch.Tensor, boxes: np.ndarray, stride: int) -> torch.Tensor:
    """Average a feature map inside each box with RoIAlign; returns ``(n, C)``."""
    rois = torch.as_tensor(boxes, dtype=feature.dtype)
    pooled = roi_align(
        feature,
        [rois],
        output_size=(2, 2),
        spatial_scale=1.0 / stride,
        sampling_ratio=2,
        aligned=True,
    )
    return pooled.mean(dim=(2, 3))


class FeatureTap:
    """Keep the outputs of chosen layers of a YOLO ``nn.Sequential`` during forward."""

    def __init__(self, layers: nn.Sequential, indices: Sequence[int]) -> None:
        """Register one forward hook per layer index."""
        self.outputs: dict[int, torch.Tensor] = {}
        self._handles = [
            layers[i].register_forward_hook(self._keep(i)) for i in indices
        ]

    def _keep(self, index: int) -> Callable[[nn.Module, object, torch.Tensor], None]:
        def hook(_module: nn.Module, _inputs: object, output: torch.Tensor) -> None:
            self.outputs[index] = output.detach()

        return hook

    def close(self) -> None:
        """Remove the hooks."""
        for handle in self._handles:
            handle.remove()
