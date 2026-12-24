"""Config overrides, the appearance embedder and the annotation reader (no dataset needed)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from mcmot.osnet import OSNetAIN
from mcmot.run import load_config
from mcmot.tracking import AppearanceEmbedder, torch_device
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


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Random OSNet weights in the published format, so the tests need no download."""
    torch.manual_seed(0)
    state = {f"module.{k}": v for k, v in OSNetAIN().state_dict().items()}
    state["module.classifier.weight"] = torch.zeros(4101, 512)
    path = tmp_path_factory.mktemp("osnet") / "osnet.pth"
    torch.save(state, path)
    return path


@pytest.mark.parametrize("device, index", [(0, 0), (2, 2), ("1", 1), ("cuda:3", 3), ("cuda", 0), ("0,1", 0),
                                           (None, 0)])
def test_torch_device(monkeypatch, device, index):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert torch_device(device) == torch.device("cuda", index)
    assert torch_device("cpu") == torch.device("cpu")


def test_embedder_accepts_boxes_thinner_than_a_pixel_and_at_the_border(weights):
    image = np.random.default_rng(0).integers(0, 255, (100, 100, 3), np.uint8)
    boxes = np.array([[10.2, 10.0, 10.9, 50.0], [100.0, 90.0, 100.0, 100.0], [-5.0, -5.0, 20.0, 20.0]])
    emb = AppearanceEmbedder("cpu", weights)
    feats = emb(image, boxes)
    assert feats.shape == (3, 512)
    np.testing.assert_allclose(np.linalg.norm(feats, axis=1), 1, atol=1e-5)
    assert emb(image, np.zeros((0, 4))).shape == (0, 512)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_embedder_uses_the_requested_gpu(weights):
    emb = AppearanceEmbedder(1, weights)
    assert next(emb.model.parameters()).device.index == 1
    for current in (0, 1):  # Ultralytics changes the current GPU between calls
        with torch.cuda.device(current):
            assert emb(np.zeros((50, 50, 3), np.uint8), np.array([[0.0, 0.0, 20.0, 40.0]])).shape == (1, 512)
