"""Check the run-time cue estimators against JAAD's human labels.

For pedestrians with behaviour labels in the JAAD test split, sample frames, run the pose model on
the frame, match the detection to the labelled box (IoU >= 0.5) and compare:
  looking  (nose + both eyes visible)  vs  label 'look'
  walking  (ankle-gap oscillation over 0.5 s)  vs  label 'action'

Usage: python scripts/validate_cues.py --clips data/JAAD_clips --max-peds 60
"""
import argparse, json, os, pickle, random, sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crosscast.live import KP_LANK, KP_RANK, looking, walking  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=os.path.join(ROOT, "data", "JAAD_clips"))
    ap.add_argument("--max-peds", type=int, default=60)
    a = ap.parse_args()
    from ultralytics import YOLO
    pose = YOLO(os.path.join(ROOT, "models", "yolo11n-pose.pt"))
    db = pickle.load(open(os.path.join(ROOT, "data", "JAAD", "data_cache", "jaad_database.pkl"), "rb"))
    ids = [l.strip() for l in open(os.path.join(ROOT, "data", "JAAD", "split_ids", "default", "test.txt"))]
    peds = [(v, p) for v in ids for p in db[v]["ped_annotations"] if "b" in p]
    random.Random(0).shuffle(peds)
    look_pairs, walk_pairs, n_used = [], [], 0
    for vid, pid in peds:
        if n_used >= a.max_peds:
            break
        if n_used and n_used % 5 == 0:
            print("pedestrians", n_used, flush=True)
        path = os.path.join(a.clips, f"{vid}.mp4")
        if not os.path.exists(path):
            continue
        p = db[vid]["ped_annotations"][pid]
        fr, bb = p["frames"], p["bbox"]
        if len(fr) < 32:
            continue
        cap = cv2.VideoCapture(path)
        sx, sy = cap.get(3) / db[vid]["width"], cap.get(4) / db[vid]["height"]
        bb = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in bb]
        starts = np.linspace(0, len(fr) - 16, num=min(2, len(fr) // 16), dtype=int)
        for s in starts:
            spreads, hs, looks = [], [], []
            for k in range(s, s + 16):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fr[k]); ok, img = cap.read()
                if not ok:
                    break
                r = pose(img, conf=0.2, imgsz=960, verbose=False)[0]
                best, kb = 0, None
                for i, box in enumerate(r.boxes.xyxy.tolist()):
                    o = iou(box, bb[k])
                    if o > best:
                        best, kb = o, i
                if best < 0.5:
                    spreads.append(None); hs.append(bb[k][3] - bb[k][1]); continue
                kp, kc = r.keypoints.xy.cpu().numpy()[kb], r.keypoints.conf.cpu().numpy()[kb]
                est = looking(kp, kc)
                look_pairs.append((est, p["behavior"]["look"][k]))
                spreads.append(abs(kp[KP_LANK][0] - kp[KP_RANK][0]) if min(kc[KP_LANK], kc[KP_RANK]) > 0.4 else None)
                hs.append(bb[k][3] - bb[k][1])
            w = walking(spreads, hs)
            if w is not None:
                walk_pairs.append((w, p["behavior"]["action"][s + 15]))
        cap.release()
        n_used += 1

    def report(pairs):
        if not pairs:
            return None
        e, g = np.array(pairs).T
        tp, tn = int(((e == 1) & (g == 1)).sum()), int(((e == 0) & (g == 0)).sum())
        return dict(n=len(pairs), accuracy=round(float((e == g).mean()), 3),
                    recall=round(tp / max(int((g == 1).sum()), 1), 3), specificity=round(tn / max(int((g == 0).sum()), 1), 3),
                    label_rate=round(float(g.mean()), 3))
    res = dict(pedestrians=n_used, looking=report(look_pairs), walking=report(walk_pairs))
    json.dump(res, open(os.path.join(ROOT, "outputs", "cue_validation.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
