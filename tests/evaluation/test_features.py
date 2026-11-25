import numpy as np
import pytest
import torch

from computer_vision.evaluation.features import (
    FeatureTap,
    Letterbox,
    box_means,
    letterbox,
    map_boxes,
    masked_mean,
)


def test_letterbox_scales_long_side_and_pads_to_stride() -> None:
    image = np.zeros((2000, 1000, 3), dtype=np.uint8)
    padded, box = letterbox(image, size=1280, stride=32)
    assert box.height == 1280
    assert box.width == 640
    assert padded.shape[0] % 32 == 0
    assert padded.shape[1] % 32 == 0
    assert padded.shape[:2] == (1280, 640)


def test_letterbox_pads_odd_sizes_symmetrically() -> None:
    image = np.full((1000, 990, 3), 255, dtype=np.uint8)
    padded, box = letterbox(image, size=1280, stride=32)
    assert padded.shape[1] % 32 == 0
    assert box.left > 0
    assert padded[640, box.left - 1, 0] == 114  # padding
    assert padded[640, box.left, 0] == 255  # page


def test_map_boxes_applies_scale_and_offset() -> None:
    mapped = map_boxes(np.array([[10, 20, 30, 40]]), Letterbox(0.5, 3, 7, 100, 100))
    np.testing.assert_allclose(mapped, [[8, 17, 18, 27]])


def test_masked_mean_ignores_padding() -> None:
    feature = torch.zeros(1, 1, 4, 4)
    feature[0, 0, :, 1:3] = 1.0  # page occupies columns 1 and 2
    box = Letterbox(1.0, left=8, top=0, width=16, height=32)
    assert masked_mean(feature, box, stride=8).item() == pytest.approx(1.0)


def test_box_means_of_a_constant_map_is_the_constant() -> None:
    feature = torch.full((1, 3, 8, 8), 2.5)
    pooled = box_means(
        feature, np.array([[4.0, 4.0, 20.0, 30.0], [1.0, 1.0, 3.0, 3.0]]), 8
    )
    assert pooled.shape == (2, 3)
    torch.testing.assert_close(pooled, torch.full((2, 3), 2.5))


def test_feature_tap_keeps_layer_outputs() -> None:
    layers = torch.nn.Sequential(torch.nn.Identity(), torch.nn.ReLU())
    tap = FeatureTap(layers, [1])
    layers(torch.tensor([-1.0, 2.0]))
    torch.testing.assert_close(tap.outputs[1], torch.tensor([0.0, 2.0]))
    tap.close()
    tap.outputs.clear()
    layers(torch.tensor([1.0]))
    assert tap.outputs == {}
