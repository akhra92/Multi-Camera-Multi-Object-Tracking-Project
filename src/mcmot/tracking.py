"""Single-camera tracking with DeepSORT (one tracker per camera).

DeepSORT = Kalman filter (predicts where each track moves) + Hungarian matching of predictions to new detections,
using an appearance embedding (cosine distance) gated by motion, then IoU for the leftovers. A track is confirmed
after `n_init` consecutive hits and deleted after `max_age` missed frames.

One appearance embedder is shared by all cameras (loaded once, batched per image).
"""
import contextlib
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackObs:
    """One confirmed track matched to a detection in one frame."""
    track_id: int
    box: np.ndarray  # x1 y1 x2 y2 (the detection box)
    score: float
    feature: np.ndarray  # L2-normalised appearance embedding


def cuda_index(device) -> int | None:
    """GPU index of a detector `device` setting (1, "1", "cuda:1", "0,1" -> first GPU); None for the CPU."""
    name = str(device).lower()
    if name in ("cpu", "mps"):
        return None
    first = name.removeprefix("cuda").lstrip(":").split(",")[0].strip()
    return int(first) if first.isdigit() else 0


class AppearanceEmbedder:
    """ImageNet MobileNetV2 bottleneck features (DeepSORT-realtime's default embedder), L2-normalised."""

    def __init__(self, device=0):
        import torch
        from deep_sort_realtime.embedder.embedder_pytorch import MobileNetv2_Embedder

        self.gpu = cuda_index(device) if torch.cuda.is_available() else None
        with self._on_device():
            self.model = MobileNetv2_Embedder(half=self.gpu is not None, max_batch_size=64, bgr=True,
                                              gpu=self.gpu is not None)

    def _on_device(self):
        """The library calls a bare .cuda(), which means "the current GPU", and Ultralytics changes the current GPU:
        pin it for every call so the weights and the crops end up on the same one."""
        import torch

        return contextlib.nullcontext() if self.gpu is None else torch.cuda.device(self.gpu)

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return np.zeros((0, 1280), dtype=np.float32)
        h, w = image.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes.astype(int):
            x1, y1 = min(max(0, x1), w - 1), min(max(0, y1), h - 1)
            crops.append(image[y1:max(y1 + 1, min(h, y2)), x1:max(x1 + 1, min(w, x2))])  # at least 1 pixel
        with self._on_device():
            feats = np.asarray(self.model.predict(crops), dtype=np.float32)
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
