"""Add ground-truth markers to a rendered clip: 'crossing starts' at the labelled frame, and the warning lead time."""
import argparse, json
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--crossing-frame", type=int, required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    log = json.load(open(a.video[:-4] + ".json"))
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    warn = [i for i, l in enumerate(log) if l["warning"] and i < a.crossing_frame]
    first = warn[0] if warn else None
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if a.title:
            cv2.putText(img, a.title, (W - 12 - cv2.getTextSize(a.title, 0, 0.6, 2)[0][0], 30), 0, 0.6, (200, 200, 200), 2)
        if first is not None and i >= first:
            lead = (a.crossing_frame - first) / fps
            cv2.rectangle(img, (0, 50), (430, 88), (20, 20, 20), -1)
            cv2.putText(img, f"Warning issued {lead:.1f} s before the crossing", (10, 76), 0, 0.65, (255, 255, 255), 2)
        if a.crossing_frame <= i < a.crossing_frame + int(1.5 * fps):
            cv2.rectangle(img, (0, 92), (430, 130), (40, 140, 40), -1)
            cv2.putText(img, "Ground truth: crossing starts now", (10, 118), 0, 0.65, (255, 255, 255), 2)
        vw.write(img); i += 1
    vw.release()
    print(a.out, "lead", None if first is None else round((a.crossing_frame - first) / fps, 2))


if __name__ == "__main__":
    main()
