import numpy as np
import pytest

from npvfx import anime_composite as ac


def test_filters_never_darken():
    img = np.random.default_rng(1).random((90, 160, 3), np.float32)
    assert (ac.diffusion(img) >= img - 1e-6).all()
    assert (ac.bloom(img) >= img - 1e-6).all()


def test_para_direction_and_rim_and_shadow():
    p = ac.para(np.ones((90, 160, 3), np.float32), "#000000", light=(1.0, 0.5))
    assert p[:, :10].mean() < 0.75 and p[:, -10:].mean() > 0.99
    alpha = np.zeros((90, 160, 1), np.float32)
    alpha[20:70, 60:100] = 1
    r = ac.rim(alpha, light=(1.0, 0.5))
    assert r[:, 96:100].mean() > r[:, 60:64].mean() + 0.05
    g = ac.ground_shadow(alpha, light=(0.5, 0.0))
    assert g[70:80].mean() > 0.05 and g[:60].max() < 0.2


@pytest.mark.parametrize("look", list(ac.LOOKS))
def test_composite_deterministic(look):
    rng = np.random.default_rng(1)
    bg = (rng.random((90, 160, 3)) * 255).astype(np.uint8)
    char = np.zeros((50, 40, 4), np.uint8)
    char[..., 2], char[..., 3] = 255, 255
    a, b = ac.composite(bg, char, look=look, seed=3, reflect=0.3, rays=0.2, halo=0.2), ac.composite(bg, char, look=look, seed=3, reflect=0.3, rays=0.2, halo=0.2)
    assert a.shape == bg.shape and a.dtype == np.uint8 and (a == b).all()
    assert ac.composite(bg).shape == bg.shape                      # no character


def test_character_visible():
    bg = np.full((90, 160, 3), 128, np.uint8)
    char = np.zeros((50, 40, 4), np.uint8)
    char[..., 2], char[..., 3] = 255, 255
    a = ac.composite(bg, char, look="sunset")
    assert a[60:85, 70:90, 2].mean() > a[60:85, 70:90, 0].mean() + 40


def test_god_rays_and_halation():
    sun = np.zeros((90, 160, 3), np.float32)
    sun[10:20, 75:85] = 1
    post = np.zeros((90, 160, 1), np.float32)
    post[10:20, 75:80] = 1
    free, cut = ac.god_rays(sun, (0.5, 0.0)), ac.god_rays(sun, (0.5, 0.0), post)
    assert free[30, 80].mean() > 0.02 and free[30, 20].mean() < 1e-3
    assert cut[30, 74].mean() < free[30, 74].mean() * 0.6
    assert ac.halation(sun)[22, 80, 2] > ac.halation(sun)[22, 80, 0]


def test_io_roundtrip_and_sheet(tmp_path):
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    ac.write(str(tmp_path / "a" / "x.png"), img)
    assert np.array_equal(ac.read(str(tmp_path / "a" / "x.png")), img)
    with pytest.raises(FileNotFoundError):
        ac.read(str(tmp_path / "missing.png"))
    (tmp_path / "bad.png").write_bytes(b"not an image")
    with pytest.raises(ValueError):
        ac.read(str(tmp_path / "bad.png"))
    assert ac.sheet(img, None, (0.5, 1.0), 0.8, width=30).shape[0] == 20
