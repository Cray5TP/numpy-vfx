import numpy as np
import pytest

from npvfx import grade


def test_original_is_identity_on_gray():
    gray = np.full((2, 2, 3), 0.5, np.float32)
    assert np.allclose(grade.apply(gray, "original"), 0.5, atol=1e-4)
    assert np.allclose(grade.contrast(np.full((1, 1, 3), grade.PIVOT, np.float32), 1.5), grade.PIVOT)


@pytest.mark.parametrize("look", list(grade.LOOKS))
def test_all_looks(look):
    img = np.random.default_rng(0).random((32, 48, 3)).astype(np.float32)
    out = grade.apply(img, look, seed=1)
    assert out.shape == img.shape and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1


def test_write_cube(tmp_path):
    p = tmp_path / "x.cube"
    grade.write_cube("film_2383", str(p), n=5)
    rows = [list(map(float, l.split())) for l in p.read_text().splitlines()[4:]]
    assert len(rows) == 125 and rows[1][0] > rows[0][0] and abs(rows[1][2] - rows[0][2]) < 0.05


def test_label_default_font():
    img = np.zeros((60, 120, 3), np.uint8)
    assert grade.label(img, "Look").max() > 0
