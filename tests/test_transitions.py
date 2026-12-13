import numpy as np
import pytest

from npvfx import transitions as T


def gradients(h=64, w=64):
    x = np.broadcast_to(np.linspace(0, 255, w, dtype=np.uint8), (h, w))
    y = np.broadcast_to(np.linspace(0, 255, h, dtype=np.uint8)[:, None], (h, w))
    a = np.dstack([x, y, np.full((h, w), 40, np.uint8)])
    b = a[::-1, ::-1].copy()
    b[..., 2] = 220
    return a, b


TRANSITIONS = [T.whip, T.zoom_through, T.spin, T.iris, T.flood, T.wipe, T.blur_dissolve, T.glitch, T.blinds, T.leak]


@pytest.mark.parametrize("fn", TRANSITIONS, ids=lambda f: f.__name__)
def test_endpoints_shape_dtype(fn):
    a, b = gradients()
    assert np.array_equal(fn(a, b, 0.0), a)
    assert np.array_equal(fn(a, b, 1.0), b)
    mid = fn(a, b, 0.5)
    assert mid.shape == a.shape and mid.dtype == np.uint8


@pytest.mark.parametrize("d", ["left", "right", "up", "down"])
def test_directions(d):
    a, b = gradients()
    for fn in (T.whip, T.wipe):
        assert fn(a, b, 0.5, d).shape == a.shape


def test_ease():
    assert T.ease(0) == 0 and T.ease(1) == 1 and abs(T.ease(0.5) - 0.5) < 1e-9
    assert abs(T.out_back(0)) < 1e-9 and abs(T.out_back(1) - 1) < 1e-9


def test_fit_flash():
    a, _ = gradients()
    assert T.fit(a, 32, 48, 1.2).shape == (48, 32, 3)
    assert np.array_equal(T.flash(a, 0), a) and (T.flash(a, 1) == 255).all()


def test_text_and_lines():
    f = np.zeros((120, 200, 3), np.uint8)
    T.wobble_text(f, T.letter_sprites("Hi", 40), 100, 30, 1.0)       # default font
    assert f.max() > 100
    g = np.zeros((60, 80, 3), np.uint8)
    T.draw_on(g, T.squiggle(80, 60), 0.5)
    assert g.max() == 255
