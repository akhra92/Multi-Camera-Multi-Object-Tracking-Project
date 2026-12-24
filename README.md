# Multi-Camera Multi-Object Tracking

Track every pedestrian across 7 overlapping cameras and give each person **one identity in all cameras**, on the
[WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) dataset. The pipeline uses only pretrained models
(no training).

![Tracking demo: cameras C1, C3, C6 and the bird's-eye view](assets/demo.gif)

*Model predictions on WILDTRACK (20 s of the 2 fps sequence, played at 2x). Box colour and number = global identity:
the same person keeps the same number in every camera. Bird's-eye view: coloured dots and trails = tracker, grey rings
= ground truth.*

Pipeline:

```
7 camera frames ─► YOLO11 person detection ─► appearance embedding ─► DeepSORT (one tracker per camera)
                                                                                │  local tracks
                                       foot point ─► ground plane (calibration) ┘
                                                          │
           fuse cameras per frame (same place = same person) ─► ground-plane tracking ─► global ids ─► MOTA / IDF1
```

## Setup

```bash
uv sync                                   # Python 3.10-3.12, CUDA PyTorch
bash scripts/download_wildtrack.sh        # ~6.8 GB -> data/Wildtrack
uv run pytest                             # unit tests (+ a calibration check once the data is present,
                                          #  + app tests after `uv sync --group app`)
```

## Run

```bash
uv run python -m mcmot.run                                   # all 400 frames, writes outputs/wildtrack/
uv run python -m mcmot.run --set frames=test                 # standard test split (last 40 frames)
uv run python -m mcmot.run --set tracker.max_age=10 association.fuse_radius_cm=100 --no-video
```

Outputs in `outputs/wildtrack/`: `metrics.json`, `tracks_per_camera.csv` (box, local id, global id, ground
position per camera and frame), `tracks_ground.csv` (one ground position per person and frame), `tracking.mp4`
(7 views + bird's-eye view).

All seven cameras at one moment:

![All 7 cameras and the bird's-eye view at one frame](assets/demo_all_cameras.jpg)

Regenerate both images from a finished run (no models needed): `uv run python scripts/make_demo.py`
(`--cams`, `--start`, `--frames` choose the cameras and the time window).

## Streamlit app

An interactive demo that runs on GPU or CPU and needs no dataset download.

- **Track a video**: upload any video, or leave the uploader empty to use the default video (WILDTRACK camera C1).
  YOLO11 + DeepSORT; one uncalibrated video has no ground plane, so ids are per-video track ids. Output: annotated
  video + tracks CSV.
- **Multi-camera (WILDTRACK sample)**: the full pipeline on a bundled 20-frame, 7-camera sample at half resolution
  (`assets/sample/wildtrack`, calibration scaled to match). Output: the 7 views with global ids, the bird's-eye view,
  and MOTA / IDF1.

```bash
uv sync --group app
uv run streamlit run streamlit_app/app.py
```

Timing with YOLO11s (default video / multi-camera sample): about 80 s / 3 min on 2 CPU cores, 35 s / 45 s on an
RTX 3090 (tracking and video encoding stay on the CPU). The YOLO and OSNet weights download on the first run.

Regenerate the bundled sample from the full dataset: `uv run python scripts/make_app_sample.py`.

## Dataset: WILDTRACK

7 synchronised HD cameras (1920x1080) filming a square at EPFL, with heavily overlapping views. 400 annotated frames
per camera at 2 fps (every 5th frame of the 10 fps video), 313 pedestrian identities. Each annotation gives a person's
position on a 12 m x 36 m ground grid (2.5 cm cells) plus their box in every camera that sees them. All cameras are
calibrated (intrinsics + extrinsics), which is what makes cross-camera association possible.

## Pipeline

| Step | Module | What happens |
|---|---|---|
| 1. Load | `wildtrack.py` | Read the 7 images of a frame (already undistorted), annotations and calibration. |
| 2. Detect | `detection.py` | COCO-pretrained YOLO11m, class *person*, input 1280 px, confidence ≥ 0.3. |
| 3. Embed | `tracking.py`, `osnet.py` | Crop every box, resize to 256x128, OSNet-AIN x1.0 person re-identification features (trained on MSMT17; 512-d, L2-normalised). |
| 4. Track per camera | `tracking.py` | DeepSORT: Kalman-filter motion prediction + Hungarian matching on appearance (cosine) gated by motion, then IoU. Confirmed after 2 hits, dropped after 5 missed frames. |
| 5. Project | `geometry.py` | Bottom-centre of each box (the feet) → ground plane via the homography `H = K [r1 r2 t]`. Boxes whose feet land outside the annotated area are dropped (WILDTRACK labels only that area). |
| 6. Fuse cameras | `association.py` | Per frame, ground points of different cameras within 1.25 m are one person (complete linkage, at most one box per camera), merging pairs that are close and look alike first. Position = mean. People seen by only one camera are dropped: those points are mostly occluded boxes projected to the wrong place. |
| 7. Track on the ground | `association.py` | Hungarian matching of fused people to global tracks: cost = distance to the predicted position (constant velocity, gate 1 m per 0.5 s) − share of the person's DeepSORT ids that already belong to that track (ID votes, which widen the gate to 2 m per frame) + appearance distance (above 0.3 it is somebody else). New tracks for unmatched people; tracks end after 5 unseen frames; tracks shorter than 5 frames are dropped. |
| 8. Evaluate | `evaluate.py` | MOTA / IDF1 per camera, across cameras, and on the ground plane. |

## Metrics

| Name | Measures |
|---|---|
| **MOTA** | 1 − (misses + false positives + id switches) / ground-truth objects. Detection-dominated. |
| **IDF1** | Share of detections assigned the correct identity over time. Identity-dominated. |
| per camera C1–C7 | Single-camera tracking (local DeepSORT ids, box IoU ≥ 0.5), on all track boxes in the annotated area, before the global stage drops any. |
| cross_camera | All cameras together with global ids: a person must keep the same id in every camera. |
| ground | Ground-plane positions with global ids (match within 1 m), the usual WILDTRACK tracking metric. |

Ground-truth boxes are clipped to the image before matching: 18 % of them extend past its border, where no detector
can predict.

## Results

Pretrained models only, RTX 3090, ~8 min for 400 frames x 7 cameras (detection dominates).

| View | All 400 frames: MOTA | IDF1 | Precision | Recall | Test split (last 40): MOTA | IDF1 |
|---|---|---|---|---|---|---|
| **ground** (1 m) | **0.519** | **0.692** | 0.796 | 0.709 | **0.647** | **0.819** |
| cross_camera (boxes, global ids) | 0.370 | 0.561 | 0.803 | 0.520 | 0.412 | 0.639 |
| per camera, mean C1-C7 | 0.227 | 0.478 | 0.720 | 0.601 | 0.275 | 0.546 |

313 people in the ground truth, 283 global identities found. Camera C4 is the weak one (MOTA −0.46): it sees mostly
the edge of the area, where few people are annotated. The association settings (`fuse_radius_cm`, `min_cameras`)
were chosen by comparing a few values on all 400 frames (the appearance settings only on the first 360), so treat these numbers as a baseline, not a benchmark
result. For comparison, published multi-view trackers trained on WILDTRACK reach ground MOTA around 0.85-0.9.

What the association redesign changed (same detections, all frames, ground plane; the DeepSORT tracks change only in
the last row):

| Association | MOTA | IDF1 |
|---|---|---|
| Tracklet clustering, all boxes | −0.439 | 0.450 |
| + drop boxes outside the annotated area | −0.274 | 0.470 |
| Fuse per frame + ground tracking (1 camera enough) | 0.239 | 0.482 |
| + require ≥ 2 cameras | 0.492 | 0.580 |
| + limit id-linked jumps to 2 m per frame | 0.498 | 0.577 |
| + OSNet instead of MobileNetV2, also used in fusing and ground tracking (final) | 0.519 | 0.692 |

## Known limitations / next steps

- Requiring 2 cameras removes most false positives but also people only one camera sees (recall 0.72).
- 2 fps is coarse for a Kalman filter: people move up to ~1 m between frames.
- Feet of people cut off by the image border or occluded project to wrong ground positions.
- Detection is per camera; multi-view detectors (MVDet, EarlyBird) fuse all views before detecting and are much
  stronger on WILDTRACK's crowded, occluded scenes.
