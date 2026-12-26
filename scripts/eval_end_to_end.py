"""End-to-end evaluation of the run-time pipeline on JAAD video.

The full pipeline (pose detector, tracker, keypoint cues, live features, model) runs on each clip.
Each labelled pedestrian is matched to a track by box overlap. For a pedestrian who crosses, the
warning lead time is the time between the first frame with P >= threshold and the start of the
crossing. For a pedestrian who never crosses, any frame with P >= threshold is a false alarm.

Usage: python scripts/eval_end_to_end.py --clips data/JAAD_clips
"""
import argparse, glob, json, os, pickle, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crosscast.live import CrossCast  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u else 0


def run_clip(path, vid, db, thr, step=2):
    v = db[vid]
    peds = {p: a for p, a in v["ped_annotations"].items() if "b" in p}
    if not peds:
        return []
    a0 = next(iter(peds.values()))["attributes"]
    ctx = dict(intersection=int(a0["intersection"] > 0), signal=int(a0["signalized"] == 2), designated=a0["designated"],
               crosswalk=0, lanes=a0["num_lanes"], two_way=a0["traffic_direction"])
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(3)), int(cap.get(4))
    sx, sy = W / v["width"], H / v["height"]
    cc = CrossCast(fps / step, (W, H), ctx, speed_kmh=20.0, thr=thr, pose_imgsz=960, local_riders=False)
    probs = {p: {} for p in peds}                        # ped -> frame -> P
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % step:
            f += 1
            continue
        items = [(b, p) for _, b, p, _ in cc.step(img) if p is not None]
        for pid, pa in peds.items():
            if f in pa["frames"]:
                g = pa["bbox"][pa["frames"].index(f)]
                g = [g[0] * sx, g[1] * sy, g[2] * sx, g[3] * sy]
                best = max(((iou(g, b), p) for b, p in items), default=(0, None))
                if best[0] >= 0.4:
                    probs[pid][f] = best[1]
        f += 1
    out = []
    for pid, pa in peds.items():
        a = pa["attributes"]
        crosses = a["crossing"] == 1
        if crosses and a["crossing_point"] not in pa["frames"]:
            continue                      # already crossing when the clip starts: no onset to predict
        event = a["crossing_point"] if crosses else pa["frames"][-1]
        before = {k: p for k, p in probs[pid].items() if k < event}
        if not before:
            continue
        hits = sorted(k for k, p in before.items() if p >= thr)
        out.append(dict(video=vid, ped=pid, crosses=bool(crosses), frames_seen=len(before),
                        warned=bool(hits), lead_s=round((event - hits[0]) / fps, 2) if hits else None,
                        max_p=round(max(before.values()), 3), event=event, fps=fps,
                        series=[[k, round(p, 3)] for k, p in sorted(before.items())]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=os.path.join(ROOT, "data", "JAAD_clips"))
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--step", type=int, default=3, help="process every n-th frame")
    ap.add_argument("--max-clips", type=int, default=0, help="0 = all clips in the folder")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th clip starting at i")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "end_to_end_jaad.json"))
    a = ap.parse_args()
    db = pickle.load(open(os.path.join(ROOT, "data", "JAAD", "data_cache", "jaad_database.pkl"), "rb"))
    rows = []
    paths = sorted(glob.glob(os.path.join(a.clips, "video_*.mp4")))
    if a.max_clips:
        paths = paths[: a.max_clips]
    i, n = map(int, a.shard.split("/"))
    paths = paths[i::n]
    for path in paths:
        vid = os.path.splitext(os.path.basename(path))[0]
        r = run_clip(path, vid, db, a.thr, a.step)
        rows += r
        print(vid, [(x["ped"], x["crosses"], x["warned"], x["lead_s"]) for x in r], flush=True)
    cr = [r for r in rows if r["crosses"]]; nc = [r for r in rows if not r["crosses"]]
    leads = [r["lead_s"] for r in cr if r["warned"]]
    summary = dict(
        clips=len({r["video"] for r in rows}), pedestrians=len(rows), crossers=len(cr), non_crossers=len(nc),
        crossers_warned=sum(r["warned"] for r in cr),
        crossers_warned_1s_ahead=sum(1 for r in cr if r["warned"] and r["lead_s"] >= 1.0),
        median_lead_s=round(float(np.median(leads)), 2) if leads else None,
        non_crossers_false_alarm=sum(r["warned"] for r in nc), threshold=a.thr)
    json.dump(dict(summary=summary, pedestrians=rows), open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
