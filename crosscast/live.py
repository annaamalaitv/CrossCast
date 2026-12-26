"""Run CrossCast on a forward-facing video (dashcam, phone on a dashboard, bus camera).

Per frame
  1. YOLO11n-pose detects every person with 17 body keypoints; ByteTrack keeps identities.
  2. Every few frames YOLO11n finds traffic lights; their colour is read from the box.
  3. For each person, the last 0.5 s of boxes and keypoints give the same features the
     model was trained on. The cues come from keypoints instead of hand labels:
       looking  nose and both eyes visible  ->  face turned towards the camera, i.e. the vehicle
       walking  the gap between the ankles oscillates over the window
       gesture  a wrist raised above its shoulder
  4. The trained model returns P(cross within 1-2 s). With the vehicle's speed it also gives
     the time to reach the person. A warning is raised when P >= 0.8 for at least 0.5 s and
     the time to reach is at most 3 s (rule chosen in scripts/alert_rule.py).

Usage:
  python -m crosscast.live --video clip.mp4 --out outputs/demo.mp4 --speed 30 \
         [--intersection 0 --signal 0 --designated 0 --lanes 2 --two-way 1]
"""
import argparse, json, os, pickle
from collections import defaultdict, deque

import cv2
import numpy as np

from crosscast.features import featurise

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KP_NOSE, KP_LEYE, KP_REYE, KP_LSH, KP_RSH, KP_LWR, KP_RWR, KP_LANK, KP_RANK = 0, 1, 2, 5, 6, 9, 10, 15, 16


def looking(kp, conf, thr=0.5):
    return int(conf[KP_NOSE] > thr and conf[KP_LEYE] > thr and conf[KP_REYE] > thr)


def gesture(kp, conf, thr=0.5):
    up = lambda w, s: conf[w] > thr and conf[s] > thr and kp[w][1] < kp[s][1]
    return int(up(KP_LWR, KP_LSH) or up(KP_RWR, KP_RSH))


def walking(spreads, box_h, thr=0.035):
    s = [x for x in spreads if x is not None]
    if len(s) < 4:
        return None
    return int(np.std(np.array(s) / max(np.mean(box_h), 1e-6)) > thr)


def on_vehicle(person, rides, thr=0.5):
    """True if the person's lower half overlaps a bicycle or motorcycle box."""
    x1, y1, x2, y2 = person
    ym = (y1 + y2) / 2
    area = max((x2 - x1) * (y2 - ym), 1e-6)
    cx = (x1 + x2) / 2
    for v in rides:
        if not (v[0] <= cx <= v[2]):
            continue
        ix = max(0.0, min(x2, v[2]) - max(x1, v[0]))
        iy = max(0.0, min(y2, v[3]) - max(ym, v[1]))
        if ix * iy / area > thr:
            return 1
    return 0


def light_colour(img, box):
    x1, y1, x2, y2 = map(int, box)
    roi = img[max(0, y1):y2, max(0, x1):x2]
    if roi.size == 0:
        return 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    bright = hsv[..., 2] > 150
    red = ((hsv[..., 0] < 10) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 100) & bright
    green = (hsv[..., 0] > 45) & (hsv[..., 0] < 95) & (hsv[..., 1] > 80) & bright
    r, g = red.sum(), green.sum()
    if max(r, g) < 6:
        return 0
    return 1 if r > g else 2


def colour(p):
    p = float(np.clip(p, 0, 1))
    return (int(80 * (1 - p)), int(200 * (1 - p) + 40 * p), int(60 + 195 * p))     # BGR green -> red


class CrossCast:
    def __init__(self, fps, size, ctx, speed_kmh, thr=0.8, warn_s=3.0, pose_imgsz=1280, local_riders=True, persist_s=0.5):
        bundle = pickle.load(open(os.path.join(ROOT, "outputs", "crosscast_model.pkl"), "rb"))
        self.model, self.cols = bundle["model"], bundle["cols"]
        from ultralytics import YOLO
        self.pose = YOLO(os.path.join(ROOT, "models", "yolo11n-pose.pt"))
        self.det = YOLO(os.path.join(ROOT, "models", "yolo11n.pt"))
        local = os.path.join(ROOT, "models", "chennai_yolo11n.pt")       # two-wheelers, bicycles, autos on Indian roads
        self.det_local = YOLO(local) if (local_riders and os.path.exists(local)) else None
        self.pose_imgsz = pose_imgsz
        self.persist = max(1, int(round(persist_s * fps)))
        self.run = defaultdict(int)          # consecutive frames with P >= thr
        self.fps, (self.W, self.H) = fps, size
        self.win = max(5, int(round(0.5 * fps)))
        self.ctx, self.speed, self.thr, self.warn_s = ctx, speed_kmh, thr, warn_s
        self.tracks = defaultdict(lambda: deque(maxlen=self.win))
        self.prob = {}
        self.light, self.events, self.i = 0, [], 0

    def step(self, img):
        d = self.det(img, classes=[1, 3, 9], conf=0.3, verbose=False)[0]      # bicycle, motorcycle, traffic light
        dets = list(zip(d.boxes.xyxy.tolist(), d.boxes.cls.int().tolist()))
        rides = [b for b, c in dets if c in (1, 3)]
        if self.det_local is not None:
            dl = self.det_local(img, conf=0.3, imgsz=960, verbose=False)[0]
            rides += [b for b, c in zip(dl.boxes.xyxy.tolist(), dl.boxes.cls.int().tolist())
                      if self.det_local.names[c] in ("two_wheeler", "bicycle", "auto_rickshaw")]
        if self.i % 5 == 0:
            cols = [light_colour(img, b) for b, c in dets if c == 9]
            self.light = 1 if 1 in cols else (2 if 2 in cols else 0)
        r = self.pose.track(img, persist=True, tracker="bytetrack.yaml", conf=0.2, imgsz=self.pose_imgsz, verbose=False)[0]
        out = []
        if r.boxes.id is not None and r.keypoints is not None:
            kps, kcs = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
            for box, tid, kp, kc in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(), kps, kcs):
                spread = abs(kp[KP_LANK][0] - kp[KP_RANK][0]) if min(kc[KP_LANK], kc[KP_RANK]) > 0.4 else None
                self.tracks[tid].append(dict(box=box, look=looking(kp, kc), gest=gesture(kp, kc), spread=spread,
                                             occl=float(np.mean(kc < 0.3) > 0.5), riding=on_vehicle(box, rides)))
                t = self.tracks[tid]
                if sum(x["riding"] for x in t) >= max(2, 0.3 * len(t)):        # a rider, not a pedestrian
                    continue
                if len(t) < self.win:
                    out.append((tid, box, None, {}))
                    continue
                p, info = self.predict(t)
                self.prob[tid] = p if tid not in self.prob else 0.6 * p + 0.4 * self.prob[tid]
                self.run[tid] = self.run[tid] + 1 if self.prob[tid] >= self.thr else 0
                info["sustained"] = self.run[tid] >= self.persist
                out.append((tid, box, self.prob[tid], info))
        self.i += 1
        return out

    def predict(self, t):
        boxes = np.array([x["box"] for x in t]) / [self.W, self.H, self.W, self.H]
        hs = boxes[:, 3] - boxes[:, 1]
        w = walking([x["spread"] for x in t], hs * self.H)
        if w is None:                                   # ankles not visible: fall back on box motion
            w = int(np.std(np.diff((boxes[:, 0] + boxes[:, 2]) / 2)) * self.fps > 0.01)
        s = dict(boxes=boxes, occlusion=np.array([x["occl"] for x in t]), speed=np.full(len(t), self.speed), acc_sign=0,
                 look=np.array([x["look"] for x in t]), walk=np.full(len(t), w), gesture=int(any(x["gest"] for x in t)),
                 crosswalk=self.ctx["crosswalk"], ped_sign=0, light=self.light, intersection=self.ctx["intersection"],
                 signal=self.ctx["signal"], designated=self.ctx["designated"], lanes=self.ctx["lanes"], two_way=self.ctx["two_way"])
        f = featurise(s, aspect_ratio=self.W / self.H, fps=self.fps)
        p = float(self.model.predict_proba(np.array([[f[c] for c in self.cols]]))[0, 1])
        f["ttr_s"] = min(f["dist_m"] / max(self.speed / 3.6, 0.5), 30.0)
        return p, f


def draw(img, items, cc, frame_t):
    warn = []
    for tid, box, p, info in items:
        x1, y1, x2, y2 = map(int, box)
        if p is None:
            cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 180), 1)
            continue
        c = colour(p)
        th = 4 if p >= cc.thr else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        tag = f"{int(round(100 * p))}%"
        if info.get("look_last"):
            tag += " looking"
        (tw, tht), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - tht - 8), (x1 + tw + 6, y1), c, -1)
        cv2.putText(img, tag, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if info.get("sustained") and info.get("ttr_s", 99) <= cc.warn_s:
            warn.append((tid, p, info["ttr_s"]))
    H, W = img.shape[:2]
    cv2.rectangle(img, (0, 0), (W, 44), (25, 25, 25), -1)
    cv2.putText(img, "CrossCast  P(crossing within 1-2 s)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
    if warn:
        tid, p, ttr = max(warn, key=lambda x: x[1])
        msg = f"PEDESTRIAN LIKELY TO CROSS  {int(100 * p)}%  reach in {ttr:.1f} s"
        cv2.rectangle(img, (0, H - 56), (W, H), (30, 30, 200), -1)
        cv2.putText(img, msg, (14, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=30.0, help="vehicle speed, km/h")
    for k, d in (("intersection", 0), ("signal", 0), ("designated", 0), ("crosswalk", 0), ("lanes", 2), ("two-way", 1)):
        ap.add_argument(f"--{k}", type=int, default=d)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--pose-imgsz", type=int, default=1280)
    ap.add_argument("--no-local-riders", action="store_true", help="skip the Chennai two-wheeler detector")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    sc = min(1.0, a.max_width / W0)
    W, H = int(W0 * sc) // 2 * 2, int(H0 * sc) // 2 * 2
    ctx = dict(intersection=a.intersection, signal=a.signal, designated=a.designated, crosswalk=a.crosswalk,
               lanes=a.lanes, two_way=getattr(a, "two_way"))
    cc = CrossCast(fps, (W, H), ctx, a.speed, pose_imgsz=a.pose_imgsz, local_riders=not a.no_local_riders)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n_max = int(a.duration * fps) if a.duration else None
    log, n = [], 0
    while True:
        ok, img = cap.read()
        if not ok or (n_max and n >= n_max):
            break
        if sc != 1.0:
            img = cv2.resize(img, (W, H))
        items = cc.step(img)
        img, warn = draw(img, items, cc, n / fps)
        vw.write(img)
        log.append(dict(t=round(a.start + n / fps, 2),
                        people=[dict(id=t, p=None if p is None else round(p, 3)) for t, _, p, _ in items],
                        warning=[dict(id=t, p=round(p, 3), ttr_s=round(r, 2)) for t, p, r in warn]))
        n += 1
    vw.release()
    json.dump(log, open(os.path.splitext(a.out)[0] + ".json", "w"))
    print(f"{n} frames -> {a.out}; frames with a warning: {sum(1 for l in log if l['warning'])}")


if __name__ == "__main__":
    main()
