import numpy as np
import pytest

pytest.importorskip("moderngl")
from npvfx import gl_transitions as gt


def test_shader_loading_without_gl():
    assert "transition" in gt.load_shader("ZoomFlash")
    with pytest.raises(KeyError):
        gt.load_shader("nope")


def test_builtin_endpoints():
    try:
        gl = gt.GL(64, 36)
    except Exception as e:                      # no OpenGL context on this machine
        pytest.skip(f"no OpenGL context: {e}")
    a = np.full((36, 64, 3), (200, 20, 20), np.uint8)
    b = np.full((36, 64, 3), (20, 20, 200), np.uint8)
    for name in gt.CUSTOM:
        out = gl.render(name, a, b, 0.5)
        assert out.shape == a.shape and out.dtype == np.uint8
    assert np.abs(gl.render("ZoomFlash", a, b, 0.0).astype(int) - a).max() <= 2
