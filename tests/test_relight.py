import cv2
import numpy as np

from npvfx import relight as rl


def test_inflate_normals_shade():
    alpha = np.zeros((120, 160, 1), np.float32)
    cv2.circle(alpha, (80, 60), 40, 1.0, -1)
    hgt = rl.inflate(alpha, 0.3)
    assert hgt[60, 80] > 0.9 and hgt[60, 45] < 0.5 and hgt[5, 5] == 0
    s = rl.shade(rl.normals(hgt), light=(1.0, 0.5))
    assert s[60, 105] > 0.9 and s[60, 55] < 0.1


def test_cast_shadow_and_ambient():
    wall = np.zeros((120, 160, 1), np.float32)
    wall[:, 100:110] = 1
    c = rl.cast_shadow(wall, light=(1.0, 0.5))
    assert c[60, 92] > 0.5 and c[60, 120] < 0.05 and c[60, 40] < 0.05
    pit = np.ones((120, 160, 1), np.float32)
    pit[50:70, 70:90] = 0.5
    assert rl.ambient(pit, 0.1)[60, 80] > rl.ambient(pit, 0.1)[20, 20] + 0.2


def test_fog_and_dof():
    img = np.full((4, 3, 3), 0.2, np.float32)
    d = np.float32([1.0, 0.5, 0.0]).reshape(1, 3, 1).repeat(4, 0)
    f = rl.fog(img, d, "#FFFFFF")
    assert f[0, 0, 0] == 0.2 and f[0, 1, 0] > 0.25 and abs(f[0, 2, 0] - 0.2) < 1e-6
    edge = np.zeros((40, 60, 3), np.float32)
    edge[:, 30:] = 1
    near, far = np.ones((40, 60, 1), np.float32), np.zeros((40, 60, 1), np.float32)
    assert abs(rl.dof(edge, near, 1.0)[20, 29, 0]) < 1e-6
    assert rl.dof(edge, far, 1.0, 0.1)[20, 29, 0] > 0.1


def test_planes_and_glow_mask():
    pic = np.zeros((90, 160, 3), np.uint8)
    pic[:, 80:] = 200
    ls = rl.planes(pic, np.float32(pic[..., :1] > 0), 2)
    assert ls[0][..., 3].min() == 255 and ls[0][45, 82, 0] < 60 and ls[0][45, 150, 0] == 200
    assert ls[1][45, 150, 3] == 255 and ls[1][45, 10, 3] == 0 and (ls[1][..., :3] == pic).all()
    assert rl.glow_mask(pic)[45, 150, 3] > 30 and rl.glow_mask(pic)[45, 10, 3] == 0


def test_render_end_to_end():
    rng = np.random.default_rng(0)
    bg = (rng.random((72, 128, 3)) * 255).astype(np.uint8)
    depth = np.tile(np.linspace(0, 1, 128, dtype=np.float32), (72, 1))
    char = np.zeros((40, 20, 4), np.uint8)
    char[..., 1], char[..., 3] = 255, 255
    out = rl.render(bg, depth, char, look="sunset")
    assert out.shape == bg.shape and out.dtype == np.uint8
    assert rl.render(bg, depth, None, look="night").shape == bg.shape
    assert rl.sheet(bg, depth, char, (0.5, 1.0), 0.8, "noon", width=64).shape[0] == 36
