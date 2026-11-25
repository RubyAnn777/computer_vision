import numpy as np
import pandas as pd

from computer_vision.evaluation.figures import crop, draw_outcomes, markdown_table


def test_markdown_table_escapes_pipes_and_marks_missing_values() -> None:
    frame = pd.DataFrame({"a": [1, None], "b": ["x|y", "z"]})
    assert (
        markdown_table(frame) == "| a | b |\n|---|---|\n| 1.0 | x\\|y |\n| \u2013 | z |"
    )


def test_crop_is_clipped_to_the_image() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    assert crop(image, (0.0, 0.0, 10.0, 10.0), margin=0.5).shape == (10, 15, 3)


def test_draw_outcomes_leaves_the_input_unchanged() -> None:
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    drawn = draw_outcomes(
        image, [(0.9, (5.0, 5.0, 20.0, 20.0))], [(5.0, 5.0, 20.0, 20.0)], 0.5
    )
    assert image.sum() == 0
    assert drawn[5, 10, 1] == 160  # green edge of a hit
