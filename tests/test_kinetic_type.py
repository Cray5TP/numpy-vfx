import numpy as np
import pytest

from npvfx import kinetic_type as kt

SHAPE = (96, 160)
LINES = [kt.Line("Hi", 40, 500)]


def test_follower_order():
    assert kt.follower(0, 5, kt.DUR) == 1 and kt.follower(4, 5, kt.DUR) < 1 and kt.follower(4, 5, 0, "rtl") == 0


def test_static_equals_subframe_average():
    a = kt.render_text(SHAPE, LINES, 3.0)
    assert np.allclose(a, kt.render_text(SHAPE, LINES, 3.0, blur_sub=1), atol=1e-4) and a[..., 3].max() > 0.9


def test_invisible_before_start():
    assert kt.render_text(SHAPE, LINES, 0.0)[..., 3].max() < 0.05


@pytest.mark.parametrize("mode", ["fade_up", "scatter", "scale_up", "blur_in", "typewriter", "neon", "glitch"])
def test_modes(mode):
    out = kt.render_text(SHAPE, LINES, 1.0, mode=mode)
    assert out.shape == (*SHAPE, 4) and out.dtype == np.float32 and np.isfinite(out).all()


def test_over_and_behind():
    bg = np.full((*SHAPE, 3), 0.5, np.float32)
    layer = kt.render_text(SHAPE, LINES, 3.0)
    assert kt.over(bg, layer, 40).shape == bg.shape
    mask = np.zeros(SHAPE, np.float32)
    mask[:, :80] = 1
    assert kt.behind(bg, layer, mask, 40).shape == bg.shape
