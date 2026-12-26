"""Operating points of the warning rule on the end-to-end JAAD run.

Rule: warn when P >= thr for k consecutive processed frames (10 fps). For each rule, report the share of
crossers warned at least 1 s before the crossing starts, the median lead time, and the share of
non-crossers who trigger a warning. Also the per-pedestrian AUC of the peak probability.
"""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "outputs", "end_to_end_jaad.json")))["pedestrians"]


def first_alarm(series, thr, k):
    run = 0
    for f, p in series:
        run = run + 1 if p >= thr else 0
        if run >= k:
            return f
    return None


def evaluate(thr, k):
    c = n_c = fa = n_n = 0; leads = []
    for r in R:
        f = first_alarm(r["series"], thr, k)
        if r["crosses"]:
            n_c += 1
            if f is not None and (r["event"] - f) / r["fps"] >= 1.0:
                c += 1; leads.append((r["event"] - f) / r["fps"])
        else:
            n_n += 1; fa += f is not None
    return dict(threshold=thr, sustain_s=k / 10, crossers_warned_1s=round(c / n_c, 3), false_alarm_rate=round(fa / n_n, 3),
                median_lead_s=round(float(np.median(leads)), 2) if leads else None)


y = np.array([r["crosses"] for r in R]); peak = np.array([r["max_p"] for r in R])
out = dict(pedestrians=len(R), crossers=int(y.sum()), clips=len({r["video"] for r in R}),
           auc_peak_probability=round(roc_auc_score(y, peak), 3),
           operating_points=[evaluate(t, k) for t in (0.5, 0.7, 0.8, 0.9, 0.95) for k in (1, 5)])
json.dump(out, open(os.path.join(ROOT, "outputs", "end_to_end_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
