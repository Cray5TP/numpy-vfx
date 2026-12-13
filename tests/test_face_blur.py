import os

import numpy as np
import pytest

from npvfx import face_blur as fb


def test_mosaic_changes_only_the_box():
    img = np.zeros((100, 100, 3), np.uint8)
    img[40:60, 40:60] = np.arange(20, dtype=np.uint8)[None, :, None] * 10
    before = img.copy()
    fb.mosaic(img, (45, 45, 10, 10))
    assert (img[:30] == before[:30]).all()
    assert not (img[40:60, 40:60] == before[40:60, 40:60]).all()


def test_missing_model_message():
    with pytest.raises(FileNotFoundError, match="YuNet"):
        fb.detector("does-not-exist.onnx")


@pytest.mark.skipif(not os.environ.get("NPVFX_YUNET_MODEL"), reason="set NPVFX_YUNET_MODEL to the YuNet .onnx path")
def test_detector_runs_on_blank_image():
    det = fb.detector(os.environ["NPVFX_YUNET_MODEL"])
    assert fb.faces(det, np.zeros((64, 64, 3), np.uint8)) == []
