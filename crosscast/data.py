"""Build observation windows from the PIE and JAAD annotation databases.

Protocol (Kotseruba, Rasouli and Tsotsos, WACV 2021, "Benchmark for evaluating
pedestrian action prediction"):
  * each pedestrian track is cut at its crossing event (or near its end if it never crosses);
  * observation windows of 16 frames (0.5 s at 30 fps) are sampled 30-60 frames
    (1-2 s) before the event, with overlap 0.6 (PIE) or 0.8 (JAAD);
  * the label is whether the pedestrian crosses in front of the ego-vehicle.

Every window is returned in one dataset-independent schema, so a model trained on one
dataset can be evaluated on the other.
"""
import os, pickle
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OBS, TTE = 16, (30, 60)
PIE_SPLITS = {"train": ["set01", "set02", "set04"], "val": ["set05", "set06"], "test": ["set03"]}
JAAD_SPEED = {0: 0.0, 1: 15.0, 2: 35.0, 3: 20.0, 4: 20.0}     # stopped, slow, fast, decelerating, accelerating (km/h, approximate)
JAAD_ACC = {0: 0, 1: 0, 2: 0, 3: -1, 4: 1}


def _windows(n, overlap, tte=TTE, obs=OBS):
    """Start indices of observation windows in a track of length n ending at the event."""
    step = max(1, int(round(obs * (1 - overlap))))
    start, end = n - obs - tte[1], n - obs - tte[0]
    return [i for i in range(max(0, start), end + 1, step)]


def _pie_scene(traffic, frame):
    crosswalk = sign = 0
    light = 0                                   # 0 none, 1 red, 2 green
    for o in traffic.values():
        if frame not in o["frames"]:
            continue
        k = o["frames"].index(frame)
        if o["obj_class"] == "crosswalk":
            crosswalk = 1
        elif o["obj_class"] == "sign" and o.get("obj_type", 99) <= 3:   # pedestrian signs
            sign = 1
        elif o["obj_class"] == "traffic_light" and o.get("obj_type") in (0, 2):
            s = o["state"][k]
            if s == 1 or s == 2:
                light = max(light, 1)
            elif s == 3:
                light = 2
    return crosswalk, sign, light


def load_pie(split, overlap=0.6, tte=TTE):
    db = pickle.load(open(os.path.join(DATA, "PIE", "annotations", "data_cache", "pie_database.pkl"), "rb"))
    out = []
    for sid in PIE_SPLITS[split]:
        for vid, v in sorted(db[sid].items()):
            W, H, veh, traffic = v["width"], v["height"], v["vehicle_annotations"], v["traffic_annotations"]
            for pid, p in sorted(v["ped_annotations"].items()):
                a = p["attributes"]
                frames = p["frames"]
                if a["crossing_point"] not in frames:
                    continue
                end = frames.index(a["crossing_point"]) + 1
                if end < 76:                       # benchmark min_track_size for PIE
                    continue
                for i in _windows(end, overlap, tte):
                    fr = frames[i:i + OBS]
                    b = p["behavior"]
                    spd = np.array([veh[f]["OBD_speed"] for f in fr])
                    sc = _pie_scene(traffic, fr[-1])
                    out.append(dict(
                        dataset="PIE", split=split, ped=pid, video=f"{sid}/{vid}", frames=fr, tte=end - (i + OBS),
                        boxes=np.array(p["bbox"][i:i + OBS]) / [W, H, W, H],
                        occlusion=np.array(p["occlusion"][i:i + OBS]),
                        speed=spd, acc_sign=int(np.sign(np.round((spd[-1] - spd[0]) / 1.0))),
                        look=np.array(b["look"][i:i + OBS]), walk=np.array(b["action"][i:i + OBS]),
                        gesture=int(np.any(np.array(b["gesture"][i:i + OBS]) > 0)),
                        crosswalk=sc[0], ped_sign=sc[1], light=sc[2],
                        intersection=int(a["intersection"] > 0), signal=int(a["signalized"] in (2, 3)),
                        designated=int(a["signalized"] in (1, 3)), lanes=a["num_lanes"],
                        two_way=a["traffic_direction"], child=int(a["age"] == 0), group=np.nan,
                        label=int(a["crossing"] > 0), intention_prob=a["intention_prob"]))
    return out


def load_jaad(split, overlap=0.8, tte=TTE, sample="beh"):
    db = pickle.load(open(os.path.join(DATA, "JAAD", "data_cache", "jaad_database.pkl"), "rb"))
    ids = [l.strip() for l in open(os.path.join(DATA, "JAAD", "split_ids", "default", f"{split}.txt"))]
    out = []
    for vid in ids:
        v = db[vid]
        W, H, veh, traffic = v["width"], v["height"], v["vehicle_annotations"], v["traffic_annotations"]
        for pid, p in sorted(v["ped_annotations"].items()):
            if "b" not in pid and sample == "beh":
                continue
            a = p["attributes"]
            frames = p["frames"]
            end = frames.index(a["crossing_point"]) + 1 if a["crossing_point"] in frames else len(frames) - 2
            for i in _windows(end, overlap, tte):
                fr = frames[i:i + OBS]
                b = p["behavior"]
                st = [veh[f] for f in fr]
                t = traffic[fr[-1]]
                out.append(dict(
                    dataset="JAAD", split=split, ped=pid, video=vid, frames=fr, tte=end - (i + OBS),
                    boxes=np.array(p["bbox"][i:i + OBS]) / [W, H, W, H],
                    occlusion=np.array(p["occlusion"][i:i + OBS]),
                    speed=np.array([JAAD_SPEED[s] for s in st]), acc_sign=JAAD_ACC[st[-1]],
                    look=np.array(b["look"][i:i + OBS]), walk=np.array(b["action"][i:i + OBS]),
                    gesture=int(np.any(np.array(b["hand_gesture"][i:i + OBS]) > 0) or np.any(np.array(b["nod"][i:i + OBS]) > 0)),
                    crosswalk=int(t["ped_crossing"] > 0), ped_sign=int(t["ped_sign"] > 0),
                    light={0: 0, 1: 1, 2: 2}[t["traffic_light"]],
                    intersection=int(a["intersection"] > 0), signal=int(a["signalized"] == 2),
                    designated=a["designated"], lanes=a["num_lanes"], two_way=a["traffic_direction"],
                    child=int(a["age"] == 0), group=a["group_size"],
                    label=int(a["crossing"] > 0), intention_prob=np.nan))
    return out
