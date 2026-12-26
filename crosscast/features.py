"""Feature vector for one 0.5 s observation window.

Four groups, all computable at run time from a forward camera, the vehicle's speed and a map:

  motion     the pedestrian's box: position, size, lateral motion towards the road centre,
             looming (approach), stability; mirror-invariant so it holds for left- and
             right-hand traffic
  gap        vehicle speed, acceleration sign, distance proxy from box height, time-to-reach
  scene      crosswalk, pedestrian sign and traffic-light state visible; junction, signal,
             designated crossing, lanes, one- or two-way (from a map)
  cues       looking towards the vehicle, walking versus standing, starting to walk, gesture
             (annotated in the datasets; estimated by a pose model at run time)
"""
import numpy as np

FOCAL_PX_PER_W = 0.8          # focal length as a fraction of image width (about 64 degrees horizontal field of view)
PERSON_H_M = 1.7

MOTION = ["cx_off", "cy", "h", "aspect", "v_lat_in", "v_y", "loom", "jitter", "occl"]
GAP = ["speed_kmh", "acc_sign", "dist_m", "ttr_s"]
EGO = ["speed_kmh", "acc_sign", "ttr_s"]     # depend on the vehicle's own speed: partly encode the human driver's reaction
GEOM = ["dist_m"]
SCENE = ["crosswalk", "ped_sign", "light_red", "light_green", "intersection", "signal", "designated", "lanes", "two_way"]
CUES = ["look_frac", "look_last", "walk_frac", "walk_last", "start_walk", "gesture"]
GROUPS = {"motion": MOTION, "distance": GEOM, "scene": SCENE, "cues": CUES, "ego": EGO}
ALL = MOTION + GEOM + SCENE + CUES          # prediction features: camera and map only
WITH_EGO = ALL + EGO


def featurise(s, aspect_ratio=1920 / 1080, fps=30.0):
    b = s["boxes"]                                     # normalised x1, y1, x2, y2
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    h, w = b[:, 3] - b[:, 1], b[:, 2] - b[:, 0]
    n = len(b) - 1
    off = cx - 0.5
    side = np.sign(off[-1]) or 1.0
    v_lat_in = -side * (cx[-1] - cx[0]) / n * fps            # towards the image centre, image widths per second
    loom = (np.log(h[-1]) - np.log(h[0])) / n * fps           # relative growth of the box per second
    jitter = float(np.std(np.diff(cx)) * fps)
    spd = float(s["speed"][-1])
    dist = FOCAL_PX_PER_W * PERSON_H_M * aspect_ratio / max(h[-1], 1e-3)     # pinhole: focal_px * height_m / height_px
    ttr = min(dist / max(spd / 3.6, 0.5), 30.0)
    walk, look = s["walk"], s["look"]
    start_walk = int(walk[0] == 0 and walk[-1] == 1)
    f = dict(
        cx_off=abs(off[-1]), cy=cy[-1], h=h[-1], aspect=w[-1] / max(h[-1], 1e-6),
        v_lat_in=v_lat_in, v_y=(cy[-1] - cy[0]) / n * fps, loom=loom, jitter=jitter, occl=float(np.mean(s["occlusion"])),
        speed_kmh=spd, acc_sign=s["acc_sign"], dist_m=dist, ttr_s=ttr,
        crosswalk=s["crosswalk"], ped_sign=s["ped_sign"], light_red=int(s["light"] == 1), light_green=int(s["light"] == 2),
        intersection=s["intersection"], signal=s["signal"], designated=s["designated"], lanes=s["lanes"], two_way=s["two_way"],
        look_frac=float(np.mean(look)), look_last=int(look[-1]), walk_frac=float(np.mean(walk)), walk_last=int(walk[-1]),
        start_walk=start_walk, gesture=s["gesture"],
    )
    return f


def matrix(samples, cols=ALL):
    rows = [featurise(s) for s in samples]
    X = np.array([[r[c] for c in cols] for r in rows], dtype=float)
    y = np.array([s["label"] for s in samples])
    return X, y
