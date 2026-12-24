"""Single-camera tracking with DeepSORT (one tracker per camera).

DeepSORT = Kalman filter (predicts where each track moves) + Hungarian matching of predictions to new detections,
using an appearance embedding (cosine distance) gated by motion, then IoU for the leftovers. A track is confirmed
after `n_init` consecutive hits and deleted after `max_age` missed frames.

One appearance embedder is shared by all cameras (loaded once, batched per image).
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

OSNET_URL = ("https://huggingface.co/kaiyangzhou/osnet/resolve/a5c5cc037c24235cda3b21085b93ad77c9616224/"
             "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth")
OSNET_SHA256 = "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class TrackObs:
    """One confirmed track matched to a detection in one frame."""
    track_id: int
    box: np.ndarray  # x1 y1 x2 y2 (the detection box)
    score: float
    feature: np.ndarray  # L2-normalised appearance embedding


def torch_device(device):
    """torch.device for a detector `device` setting: 1, "1", "cuda:1", "0,1" (first GPU), None (GPU 0) or "cpu"."""
    import torch

    name = str(device).lower()
    if name in ("cpu", "mps") or not torch.cuda.is_available():
        return torch.device("cpu")
    first = name.removeprefix("cuda").lstrip(":").split(",")[0].strip()
    return torch.device("cuda", int(first) if first.isdigit() else 0)


def osnet_weights() -> Path:
    """OSNet-AIN x1.0 trained on MSMT17, from the author's Hugging Face page (17 MB, downloaded once)."""
    import torch

    path = Path(torch.hub.get_dir()) / "checkpoints" / "osnet_ain_x1_0_msmt17.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(OSNET_URL, str(path), hash_prefix=OSNET_SHA256)
    return path


class AppearanceEmbedder:
    """OSNet person re-identification features, L2-normalised: small cosine distance = probably the same person,
    also across cameras."""

    def __init__(self, device=0, weights: str | Path | None = None):
        import torch

        from .osnet import OSNetAIN

        self.device = torch_device(device)
        state = torch.load(weights or osnet_weights(), map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model = OSNetAIN()
        self.model.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier.")})
        self.model.eval().to(self.device)

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """BGR image, (N, 4) boxes -> (N, 512)."""
        import torch

        if len(boxes) == 0:
            return np.zeros((0, 512), dtype=np.float32)
        h, w = image.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes.astype(int):
            x1, y1 = min(max(0, x1), w - 1), min(max(0, y1), h - 1)
            crop = image[y1:max(y1 + 1, min(h, y2)), x1:max(x1 + 1, min(w, x2)), ::-1]  # at least 1 pixel, RGB
            interpolation = cv2.INTER_AREA if crop.shape[0] > 256 else cv2.INTER_LINEAR
            crops.append(cv2.resize(crop, (128, 256), interpolation=interpolation))
        x = (np.stack(crops).astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
        with torch.inference_mode():
            feats = [self.model(batch.to(self.device)).cpu() for batch in
                     torch.from_numpy(x).permute(0, 3, 1, 2).split(64)]
        feats = torch.cat(feats).numpy()
        return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)


class CameraTracker:
    def __init__(self, max_age=5, n_init=2, max_iou_distance=0.7, max_cosine_distance=0.3, nn_budget=50):
        from deep_sort_realtime.deepsort_tracker import DeepSort

        self.tracker = DeepSort(max_age=max_age, n_init=n_init, max_iou_distance=max_iou_distance,
                                max_cosine_distance=max_cosine_distance, nn_budget=nn_budget, embedder=None)

    def update(self, boxes: np.ndarray, scores: np.ndarray, feats: np.ndarray) -> list[TrackObs]:
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, feats = boxes[keep], scores[keep], feats[keep]
        dets = [([b[0], b[1], b[2] - b[0], b[3] - b[1]], float(s), "person") for b, s in zip(boxes, scores)]
        # `others` carries the detection index, so each track can be tied back to its box and embedding
        tracks = self.tracker.update_tracks(dets, embeds=list(feats), others=list(range(len(dets))))
        out = []
        for t in tracks:
            i = t.get_det_supplementary()
            if t.is_confirmed() and t.time_since_update == 0 and i is not None:
                out.append(TrackObs(int(t.track_id), boxes[i], float(scores[i]), feats[i]))
        return out
