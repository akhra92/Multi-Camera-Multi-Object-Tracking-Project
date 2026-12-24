"""Cross-camera association: turn per-camera DeepSORT tracks into global identities on the ground plane.

Two steps, run frame by frame:

1. Fuse (space). Every confirmed DeepSORT track in every camera gives one ground point (its foot point projected
   with the calibration). Points from different cameras closer than `fuse_radius` are merged into one person, with
   complete linkage (every pair in a group must be close) and at most one point per camera (a person is one box per
   camera). Pairs that are close and look alike are merged first, so in a crowd appearance decides who belongs
   together. The person's position and appearance are the means of the group.

2. Track (time). Fused people are matched to the global tracks of the previous frames with the Hungarian algorithm.
   The cost combines
     - ground distance to the track's predicted position (constant velocity), gated at `max_step`, and
     - ID votes: the share of the group's (camera, DeepSORT id) pairs that already belonged to that global track.
       Votes widen the gate to `max_jump` per elapsed frame but never remove it: when DeepSORT hands an id to
       somebody else, the global track must not follow it across the square, and
     - appearance: cosine distance between the group and the track (running mean). Above `max_appearance_distance` it
       is somebody else, whatever the position and the votes say.
   Votes carry DeepSORT's appearance-based continuity across frames; distance handles new or re-appearing tracks.
   Unmatched people start new global tracks; tracks unseen for `max_age` frames end. Global tracks shorter than
   `min_length` frames are dropped as noise.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Observation:
    """One confirmed DeepSORT track in one camera at one frame."""
    cam: int
    local_id: int
    ground: np.ndarray  # (x, y) cm
    feature: np.ndarray = field(default_factory=lambda: np.ones(1))  # L2-normalised; default: all look the same


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def fuse(obs: list[Observation], radius: float, appearance_weight: float = 0.0) -> list[list[int]]:
    """Group observations of one frame into people (lists of indices). Pairs are merged in order of
    distance / radius + appearance_weight * cosine distance."""
    n = len(obs)
    pts = np.array([o.ground for o in obs]).reshape(n, 2)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    feats = np.array([o.feature for o in obs]).reshape(n, -1)
    order = d / radius + appearance_weight * (1 - feats @ feats.T)
    group = list(range(n))
    members = {i: [i] for i in range(n)}
    pairs = sorted((order[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                   if obs[i].cam != obs[j].cam and d[i, j] <= radius)
    for _, i, j in pairs:
        a, b = group[i], group[j]
        if a == b:
            continue
        A, B = members[a], members[b]
        if {obs[k].cam for k in A} & {obs[k].cam for k in B}:
            continue  # would put two boxes of one camera on one person
        if d[np.ix_(A, B)].max() > radius:
            continue  # complete linkage: the merged group must stay compact
        for k in B:
            group[k] = a
        members[a] = A + members.pop(b)
    return list(members.values())


@dataclass
class GlobalTrack:
    gid: int
    feature: np.ndarray  # running mean appearance, L2-normalised
    positions: dict[int, np.ndarray] = field(default_factory=dict)  # frame index -> (x, y)
    last: int = 0

    def predict(self, t: int) -> np.ndarray:
        ts = sorted(self.positions)
        p = self.positions[ts[-1]]
        if len(ts) > 1:
            v = (p - self.positions[ts[-2]]) / (ts[-1] - ts[-2])
            p = p + v * min(t - ts[-1], 2)  # extrapolate at most 2 steps
        return p


class GroundTracker:
    def __init__(self, fuse_radius=75.0, max_step=150.0, vote_weight=1.0, max_age=5, min_length=3, min_cameras=1,
                 max_jump=200.0, appearance_weight=2.0, max_appearance_distance=0.3):
        self.fuse_radius, self.max_step, self.vote_weight = fuse_radius, max_step, vote_weight
        self.max_age, self.min_length, self.min_cameras = max_age, min_length, min_cameras
        self.max_jump = max_jump
        self.appearance_weight, self.max_appearance_distance = appearance_weight, max_appearance_distance
        self.tracks: list[GlobalTrack] = []
        self.local_to_global: dict[tuple[int, int], int] = {}
        self.assign: dict[tuple[int, int, int], int] = {}  # (frame, cam, local id) -> global id
        self.frame_of: dict[int, int] = {}  # frame index -> dataset frame number
        self._next = 0

    def update(self, t: int, frame: int, obs: list[Observation]) -> None:
        """t = frame index (0, 1, 2, ...), frame = dataset frame number."""
        groups = fuse(obs, self.fuse_radius, self.appearance_weight) if obs else []
        groups = [g for g in groups if len(g) >= self.min_cameras]  # seen by too few cameras = likely noise
        centers = [np.mean([obs[k].ground for k in g], axis=0) for g in groups]
        feats = [_unit(np.mean([obs[k].feature for k in g], axis=0)) for g in groups]
        active = [tr for tr in self.tracks if t - tr.last <= self.max_age]
        cost = np.full((len(groups), len(active)), 1e6)
        for i, g in enumerate(groups):
            keys = [(obs[k].cam, obs[k].local_id) for k in g]
            for j, tr in enumerate(active):
                dist = np.linalg.norm(centers[i] - tr.predict(t))
                votes = sum(self.local_to_global.get(k) == tr.gid for k in keys) / len(keys)
                look = 1 - feats[i] @ tr.feature
                near = dist <= self.max_step or (votes > 0 and dist <= self.max_jump * (t - tr.last))
                if near and look <= self.max_appearance_distance:
                    cost[i, j] = dist / self.max_step - self.vote_weight * votes + self.appearance_weight * look
        matched = {}
        if cost.size:
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1e5:
                    matched[i] = active[j]
        for i, g in enumerate(groups):
            tr = matched.get(i)
            if tr is None:
                tr = GlobalTrack(self._next, feats[i])
                self._next += 1
                self.tracks.append(tr)
            tr.positions[t] = centers[i]
            tr.last = t
            tr.feature = _unit(0.9 * tr.feature + 0.1 * feats[i])
            for k in g:
                key = (obs[k].cam, obs[k].local_id)
                self.local_to_global[key] = tr.gid
                self.assign[(frame, *key)] = tr.gid
        self.frame_of[t] = frame

    def results(self) -> tuple[dict[tuple[int, int, int], int], dict[int, dict[int, np.ndarray]]]:
        """(frame, cam, local id) -> global id, and frame -> {global id: (x, y)}, without too-short tracks."""
        keep = {tr.gid for tr in self.tracks if len(tr.positions) >= self.min_length}
        ground: dict[int, dict[int, np.ndarray]] = {}
        for tr in self.tracks:
            if tr.gid in keep:
                for t, xy in tr.positions.items():
                    ground.setdefault(self.frame_of[t], {})[tr.gid] = xy
        return {k: g for k, g in self.assign.items() if g in keep}, ground
