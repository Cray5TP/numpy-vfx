import numpy as np

from npvfx import cuts


def clip(color, n=12, fps=24, size=(48, 64)):
    rng = np.random.default_rng(color)
    base = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
    return cuts.Clip([base.copy() for _ in range(n)], fps)


def test_pivot_zoom_identity():
    img = np.random.default_rng(0).random((40, 60, 3)).astype(np.float32)
    assert np.allclose(cuts.pivot_zoom(img, 1.0), img, atol=1e-5)


def test_speed_curve_and_u_progress():
    ts, src = cuts.speed_curve([(0.0, 1.0), (1.0, 10.0)])
    assert np.all(np.diff(src) > 0) and 1.0 < src[-1] < 10.0
    p = np.array([cuts.u_progress(u) for u in np.linspace(0, 1, 101)])
    v = np.diff(p)
    assert abs(p[0]) < 1e-9 and abs(p[-1] - 1) < 1e-9 and np.all(v > 0)
    assert v[:5].mean() > 8 * v[48:52].mean()


def test_clip_get_blends():
    c = cuts.Clip([np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 255, np.uint8)], 1.0)
    assert c.dur == 2.0 and abs(c.get(0.5).mean() - 0.5) < 0.01


def test_cut_functions_shape_dtype():
    a, b = clip(1), clip(2)
    for fn in (cuts.zoom_cut, cuts.ramp_cut, cuts.hole_zoom, cuts.jigsaw):
        for t in (-0.2, 0.0, 0.2):
            out = fn(a, b, t)
            assert out.shape == (48, 64, 3) and out.dtype == np.float32, (fn.__name__, t)
            assert np.isfinite(out).all()
    out = cuts.u_ramp(a, 0.1, 0.5)
    assert out.shape == (48, 64, 3)


def test_zoom_cut_far_from_cut_is_plain_clip():
    a, b = clip(1), clip(2)
    assert np.allclose(cuts.zoom_cut(a, b, 0.4, d=0.4), b.get(0.4), atol=1e-4)    # tt/d == 1 -> scale 1
