import numpy as np
import pytest

from crosscast.data import _windows, load_pie
from crosscast.features import ALL, EGO, featurise
from crosscast.live import gesture, light_colour, looking, on_vehicle


def _sample(x0=0.70, dx=-0.01, h=0.20, look=1, walk=1):
    n = 16
    cx = x0 + dx * np.arange(n)
    boxes = np.stack([cx - 0.02, np.full(n, 0.5), cx + 0.02, np.full(n, 0.5 + h)], 1)
    return dict(boxes=boxes, occlusion=np.zeros(n), speed=np.full(n, 30.0), acc_sign=0, look=np.full(n, look),
                walk=np.full(n, walk), gesture=0, crosswalk=0, ped_sign=0, light=0, intersection=0, signal=0,
                designated=0, lanes=2, two_way=1)


def test_windows_follow_benchmark():
    w = _windows(200, overlap=0.6)
    assert w[0] == 200 - 16 - 60 and w[-1] <= 200 - 16 - 30 and np.all(np.diff(w) == 6)


def test_prediction_features_exclude_vehicle_speed():
    assert not set(EGO) & set(ALL)


def test_mirror_invariance():
    """A pedestrian walking towards the road centre from the right and from the left get the same motion features:
    the model holds for left-hand (India) and right-hand (Canada) traffic."""
    r = featurise(_sample(x0=0.70, dx=-0.01))
    l = featurise(_sample(x0=0.30, dx=+0.01))
    for k in ("cx_off", "v_lat_in", "loom", "h"):
        assert r[k] == pytest.approx(l[k])
    assert r["v_lat_in"] > 0


def test_distance_from_box_height():
    near, far = featurise(_sample(h=0.40)), featurise(_sample(h=0.10))
    assert near["dist_m"] < far["dist_m"]


def test_pie_labels_balance():
    d = load_pie("test")
    y = np.array([s["label"] for s in d])
    assert len(d) > 3000 and 0.15 < y.mean() < 0.4


def test_pose_cues():
    kp = np.zeros((17, 2)); c = np.zeros(17)
    c[[0, 1, 2]] = 0.9
    assert looking(kp, c) == 1
    c[2] = 0.1
    assert looking(kp, c) == 0
    kp[9] = [0, 10]; kp[5] = [0, 50]; c[[9, 5]] = 0.9     # wrist above shoulder
    assert gesture(kp, c) == 1


def test_rider_filter():
    person = [100, 100, 140, 220]
    bike = [95, 170, 150, 240]
    assert on_vehicle(person, [bike]) == 1
    assert on_vehicle(person, [[300, 170, 360, 240]]) == 0


def test_light_colour():
    img = np.zeros((40, 20, 3), np.uint8)
    img[5:15, 5:15] = (0, 0, 255)      # red in BGR
    assert light_colour(img, [0, 0, 20, 40]) == 1
    img[:] = 0; img[25:35, 5:15] = (0, 255, 0)
    assert light_colour(img, [0, 0, 20, 40]) == 2
