import math

from npvfx import motion as m


def test_easing_endpoints():
    for name, f in m.EASE.items():
        assert abs(f(0)) < 1e-6 and abs(f(1) - 1) < 1e-6, name


def test_css_bezier_known_value():
    assert abs(m.bezier(0.25, 0.1, 0.25, 1)(0.5) - 0.8024) < 1e-3     # CSS "ease"


def test_overshoot_curves():
    assert m.EASE["out_back"](0.7) > 1 and m.EASE["in_back"](0.2) < 0
    assert m.steps(6)(0.5) == 0.6 and m.back()(1) == 1


def test_spring_settles_and_presets():
    assert m.spring(0) == 0 and abs(m.spring(5) - 1) < 1e-3
    over, settle = m.spring_stats(*m.SPRING["snap"])
    assert abs(over - 8.1) < 0.2 and abs(settle - 0.37) < 0.02


def test_track_continuous():
    keys = [(0, 0), (0.1, 100), (0.2, 40)]
    assert abs(m.track(0.2 + 1e-4, keys) - m.track(0.2 - 1e-4, keys)) < 0.1
    assert abs(m.track(5, keys) - 40) < 0.01


def test_keyframes_and_stagger():
    assert m.kf(0.5, [(0, 0), (1, 10)], m.EASE["linear"]) == 5 and m.seg(2, 0, 1) == 1
    assert [m.stagger(i, 5, 1, "center") for i in range(5)] == [2, 1, 0, 1, 2]
    assert sorted(m.stagger(i, 5, 1, "random", 3) for i in range(5)) == [0, 1, 2, 3, 4]
    assert m.jitter(2, 5) == m.jitter(2, 5) and -1 <= m.jitter(2, 5) <= 1


def test_timing():
    assert m.read_hold("a") == 0.7
    assert abs(m.duration_for(800) - 0.6) < 1e-9
    assert m.beat_frame(1, 120, 30) == 15 and m.beat_frame(3, 88, 24) == 49
    assert m.pulse(0, 120) == 1 and m.pulse(0.25, 120) < 0.06
    assert m.on_twos(0.1, 24) == 2 / 24


def test_camera_helpers():
    assert m.punch(0, [0]) == 1.03 and m.punch(1, [0]) < 1.001
    assert m.shake(1, 0) == (0.0, 0.0)
    assert abs(m.expo_zoom(0.5, 1, 4) - 2) < 1e-9 and abs(math.prod(m.squash(0.75)) - 1) < 1e-9
    ts = m.subframe_times(1.0, 1 / 30)
    assert len(ts) == 8 and ts[-1] == 1.0
    assert m.pop(0, 1) == (0.0, 0.0) and abs(m.slam(3, 0) - 1) < 0.01
    assert m.rise(0, 0) == (24, 0) and m.rise(1, 0) == (0, 1)
