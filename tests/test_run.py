"""Config overrides, the appearance embedder and the annotation reader (no dataset needed)."""
from pathlib import Path

import numpy as np
import pytest

from mcmot.run import load_config
from mcmot.tracking import AppearanceEmbedder, cuda_index
from mcmot.wildtrack import is_visible

CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "wildtrack.yaml")


def test_overrides_change_the_config():
    cfg = load_config(CONFIG, ["frames=test", "association.fuse_radius_cm=60"])
    assert cfg["frames"] == "test" and cfg["association"]["fuse_radius_cm"] == 60


@pytest.mark.parametrize("item", ["association.fuse_radius=60", "nope.x=1", "frames.x=1", "framse=test"])
def test_unknown_override_is_rejected(item):
    with pytest.raises(ValueError, match="unknown config key"):
        load_config(CONFIG, [item])


def test_box_starting_at_minus_one_is_visible():
    assert is_visible({"xmin": -1, "ymin": 239, "xmax": 156, "ymax": 686})
    assert not is_visible({"xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1})


@pytest.mark.parametrize("device, index", [(0, 0), (2, 2), ("1", 1), ("cuda:3", 3), ("cuda", 0), ("0,1", 0),
                                           (None, 0), ("cpu", None)])
def test_cuda_index(device, index):
    assert cuda_index(device) == index


def test_embedder_accepts_boxes_thinner_than_a_pixel_and_at_the_border():
    image = np.zeros((100, 100, 3), np.uint8)
    boxes = np.array([[10.2, 10.0, 10.9, 50.0], [100.0, 90.0, 100.0, 100.0], [-5.0, -5.0, 20.0, 20.0]])
    assert AppearanceEmbedder("cpu")(image, boxes).shape == (3, 1280)


def test_embedder_uses_the_requested_gpu():
    torch = pytest.importorskip("torch")
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    emb = AppearanceEmbedder(1)
    assert next(emb.model.model.parameters()).device.index == 1
    for current in (0, 1):  # Ultralytics changes the current GPU between calls
        with torch.cuda.device(current):
            assert emb(np.zeros((50, 50, 3), np.uint8), np.array([[0.0, 0.0, 20.0, 40.0]])).shape == (1, 1280)
