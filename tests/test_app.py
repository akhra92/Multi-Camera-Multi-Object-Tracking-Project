"""The Streamlit app with fake models (skipped without `uv sync --group app`)."""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

st = pytest.importorskip("streamlit")
pytest.importorskip("imageio_ffmpeg")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py")


class FakeDetector:
    def __init__(self, *args, **kwargs):
        pass

    def with_settings(self, **kwargs):
        return self

    def __call__(self, images):
        return [(np.zeros((0, 4)), np.zeros(0)) for _ in images]


class FakeEmbedder:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, image, boxes):
        return np.zeros((len(boxes), 1280), np.float32)


class Upload:
    def __init__(self, name: str, data: bytes):
        self.name, self.data, self.file_id = name, data, "test"

    def getbuffer(self):
        return self.data


def run_app(monkeypatch, tmp_path, upload):
    monkeypatch.setattr("mcmot.detection.PersonDetector", FakeDetector)
    monkeypatch.setattr("mcmot.tracking.AppearanceEmbedder", FakeEmbedder)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=60).run()


def buttons(at) -> set[str]:
    return {b.key for b in at.button}


def test_unreadable_upload_keeps_the_multi_camera_tab(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path, Upload("bad.mp4", b"not a video"))
    assert not at.exception and len(at.error) == 1
    assert buttons(at) == {"run_multi"}


def test_high_frame_rate_upload(monkeypatch, tmp_path):
    path = tmp_path / "fast.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 240, (320, 240))
    for _ in range(60):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    at = run_app(monkeypatch, tmp_path, Upload("fast.mp4", path.read_bytes()))
    assert not at.exception and buttons(at) == {"run_video", "run_multi"}


def test_both_tabs_run_without_detections(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path, None)
    at.number_input[1].set_value(10)
    for key in ("run_video", "run_multi"):
        at.button(key=key).click().run()
        assert not at.exception
