import numpy as np

from mcmot.association import GroundTracker, Observation, fuse
from mcmot.evaluate import evaluate, iou_distance
from mcmot.geometry import Camera, foot_points


def make_camera(yaw_deg: float, pos) -> Camera:
    """Camera at `pos` (cm, z up) looking down at the ground at 30 degrees, rotated by `yaw`."""
    K = np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1.0]])
    yaw, tilt = np.radians(yaw_deg), np.radians(120)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    R = Rx @ Rz
    return Camera("synthetic", K, R, -R @ np.asarray(pos, float))


def test_ground_projection_round_trip():
    cam = make_camera(20, [0, -1500, 600])
    xy = np.array([[0, 0], [250, 400], [-300, 800]], float)
    np.testing.assert_allclose(cam.image_to_ground(cam.ground_to_image(xy)), xy, atol=1e-6)


def test_foot_point_is_bottom_centre():
    np.testing.assert_allclose(foot_points(np.array([[10, 20, 30, 120]])), [[20, 120]])


def test_fuse_groups_cameras_by_ground_position():
    obs = [Observation(0, 1, np.array([0.0, 0.0])), Observation(1, 5, np.array([40.0, 0.0])),
           Observation(2, 9, np.array([0.0, 30.0])), Observation(0, 2, np.array([1000.0, 0.0])),
           Observation(1, 6, np.array([1030.0, 0.0]))]
    groups = sorted(sorted(g) for g in fuse(obs, radius=100))
    assert groups == [[0, 1, 2], [3, 4]]


def test_fuse_keeps_one_box_per_camera():
    obs = [Observation(0, 1, np.array([0.0, 0.0])), Observation(0, 2, np.array([20.0, 0.0])),
           Observation(1, 1, np.array([10.0, 0.0]))]
    assert all(len({obs[k].cam for k in g}) == len(g) for g in fuse(obs, radius=100))


def test_fuse_prefers_people_who_look_alike():
    """Camera 1's person stands slightly closer to the wrong person of camera 0, but looks like the other one."""
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    obs = [Observation(0, 1, np.array([0.0, 0.0]), red), Observation(0, 2, np.array([90.0, 0.0]), blue),
           Observation(1, 1, np.array([40.0, 0.0]), blue)]
    assert sorted(map(sorted, fuse(obs, radius=100))) == [[0, 2], [1]]
    assert sorted(map(sorted, fuse(obs, radius=100, appearance_weight=2))) == [[0], [1, 2]]


def test_ground_tracker_starts_a_new_id_for_somebody_who_looks_different():
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    tr = GroundTracker(fuse_radius=100, max_step=100, min_length=1, min_cameras=2)
    for t, look in enumerate([red, red, red, blue]):  # same place, same DeepSORT ids
        tr.update(t, t, [Observation(c, 1, np.array([0.0, 0.0]), look) for c in (0, 1)])
    assign, _ = tr.results()
    assert assign[(0, 0, 1)] == assign[(2, 0, 1)] != assign[(3, 0, 1)]


def test_ground_tracker_keeps_identity_while_walking():
    tr = GroundTracker(fuse_radius=100, max_step=100, min_length=1, min_cameras=2)
    for t in range(6):  # two people walking in parallel, 10 m apart, seen by cameras 0 and 1
        obs = [Observation(c, 10 * c + p, np.array([60.0 * t + 5 * c, 1000.0 * p])) for p in (0, 1) for c in (0, 1)]
        tr.update(t, 5 * t, obs)
    assign, ground = tr.results()
    assert len({g for d in ground.values() for g in d}) == 2
    assert assign[(0, 0, 0)] == assign[(25, 1, 10)] != assign[(25, 0, 1)]
    np.testing.assert_allclose(ground[25][assign[(25, 0, 0)]], [302.5, 0])


def test_ground_tracker_does_not_follow_a_switched_local_id():
    """DeepSORT id 1 of camera 0 moves to somebody 9 m away: that is a new person, not a 9 m step."""
    tr = GroundTracker(fuse_radius=100, max_step=100, max_jump=200, min_length=1, min_cameras=2)
    for t in range(4):
        tr.update(t, t, [Observation(0, 1, np.array([0.0, 0.0])), Observation(1, 1, np.array([10.0, 0.0]))])
    tr.update(4, 4, [Observation(0, 1, np.array([900.0, 0.0])), Observation(2, 7, np.array([910.0, 0.0]))])
    assign, _ = tr.results()
    assert assign[(4, 0, 1)] != assign[(3, 0, 1)]


def test_ground_tracker_local_id_bridges_a_step_beyond_max_step():
    tr = GroundTracker(fuse_radius=100, max_step=100, max_jump=200, min_length=1, min_cameras=2)
    for t, x in enumerate([0.0, 0.0, 150.0]):
        tr.update(t, t, [Observation(c, 1, np.array([x, 0.0])) for c in (0, 1)])
    assign, _ = tr.results()
    assert assign[(2, 0, 1)] == assign[(0, 0, 1)]


def test_iou_distance_threshold():
    d = iou_distance([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 5, 15, 15]], 0.5)
    assert d[0, 0] == 0 and np.isnan(d[0, 1])


def test_perfect_prediction_scores_one():
    gt = {f: [{"person_id": 3, "world": (10.0 * f, 0.0), "boxes": {0: (0, 0, 10, 20), 1: (5, 5, 15, 25)}}]
          for f in range(4)}
    rows = [{"frame": f, "cam": c, "local_id": 1, "global_id": 0, "box": b}
            for f, people in gt.items() for c, b in people[0]["boxes"].items()]
    ground = {f: {0: np.array(people[0]["world"])} for f, people in gt.items()}
    m = evaluate(gt, rows, rows, ground, num_cameras=2, image_size=(100, 100))
    for name in ("C1", "C2", "cross_camera", "ground"):
        assert m[name]["mota"] == 1.0 and m[name]["idf1"] == 1.0


def test_per_camera_scores_include_boxes_the_global_stage_dropped():
    gt = {f: [{"person_id": 3, "world": (0.0, 0.0), "boxes": {0: (0, 0, 10, 20)}}] for f in range(4)}
    good = [{"frame": f, "cam": 0, "local_id": 1, "global_id": 0, "box": (0, 0, 10, 20)} for f in range(4)]
    dropped = [{"frame": f, "cam": 0, "local_id": 2, "box": (50, 50, 60, 70)} for f in range(4)]
    m = evaluate(gt, good + dropped, good, {f: {0: np.zeros(2)} for f in range(4)}, 1, (100, 100))
    assert m["C1"]["num_false_positives"] == 4 and m["cross_camera"]["num_false_positives"] == 0


def test_ground_truth_boxes_are_clipped_to_the_image():
    """Only the right third of the person is inside the image; a detector can find no more than that."""
    gt = {0: [{"person_id": 3, "world": (0.0, 0.0), "boxes": {0: (-20, 0, 10, 20)}}]}
    rows = [{"frame": 0, "cam": 0, "local_id": 1, "global_id": 0, "box": (0, 0, 10, 20)}]
    m = evaluate(gt, rows, rows, {0: {0: np.zeros(2)}}, 1, (100, 100))
    assert m["C1"]["recall"] == 1.0 and m["cross_camera"]["recall"] == 1.0
