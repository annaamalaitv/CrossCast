"""Train and evaluate the crossing predictor.

Experiments
  1. PIE benchmark: train on PIE train+val, test on PIE test, for four feature sets
     (motion, +scene, +cues, all) to show what each group of signs adds. Two reference
     rows add the vehicle's own speed; it is excluded from the product because the human
     driver slowing down already encodes their reaction to the pedestrian.
  2. Generalisation: the PIE model tested on JAAD (other cities and countries) without retraining.
  3. Horizon: accuracy when predicting 0.5 to 3 s ahead.
  4. Feature importance (permutation, on the PIE test set).
"""
import json, os, pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from crosscast.data import load_jaad, load_pie
from crosscast.features import ALL, CUES, EGO, GEOM, MOTION, SCENE, WITH_EGO, matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
SETS = {"motion": MOTION + GEOM, "motion+scene": MOTION + GEOM + SCENE,
        "motion+cues": MOTION + GEOM + CUES, "all": ALL,
        "reference: all + vehicle speed": WITH_EGO, "reference: vehicle speed only": EGO}
DEPLOY = "all"


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def scores(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(acc=round(accuracy_score(y, yh), 3), auc=round(roc_auc_score(y, p), 3), f1=round(f1_score(y, yh), 3),
                precision=round(precision_score(y, yh), 3), recall=round(recall_score(y, yh), 3), n=int(len(y)))


def main():
    os.makedirs(OUT, exist_ok=True)
    tr, te = load_pie("train") + load_pie("val"), load_pie("test")
    jte = load_jaad("test") + load_jaad("train") + load_jaad("val")
    res = {"benchmark": {}, "protocol": "obs 16 frames (0.5 s), event 30-60 frames (1-2 s) ahead; PIE train sets 01,02,04,05,06, test set 03"}
    for name, cols in SETS.items():
        Xtr, ytr = matrix(tr, cols); Xte, yte = matrix(te, cols)
        m = model().fit(Xtr, ytr)
        res["benchmark"][name] = scores(yte, m.predict_proba(Xte)[:, 1])
        print(name, res["benchmark"][name])
        if name == DEPLOY:
            final, final_cols = m, cols
            Xj, yj = matrix(jte, cols)
            res["jaad_zero_shot_pie_model"] = scores(yj, m.predict_proba(Xj)[:, 1])
            print("JAAD zero-shot", res["jaad_zero_shot_pie_model"])
            pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=0)
            res["importance"] = sorted(([c, round(float(v), 4)] for c, v in zip(cols, pi.importances_mean)), key=lambda x: -x[1])
    # one model across datasets: PIE (Toronto) + JAAD (North America and Europe) training splits
    both = tr + load_jaad("train") + load_jaad("val")
    Xb, yb = matrix(both, ALL)
    mb = model().fit(Xb, yb)
    Xp, yp = matrix(te, ALL); Xj2, yj2 = matrix(load_jaad("test"), ALL)
    res["combined"] = {"PIE test": scores(yp, mb.predict_proba(Xp)[:, 1]), "JAAD test": scores(yj2, mb.predict_proba(Xj2)[:, 1])}
    print("combined", res["combined"])
    final = mb
    # prediction horizon: re-sample windows at different times-to-event
    res["horizon"] = {}
    for lo, hi in ((15, 30), (30, 45), (45, 60), (60, 90)):
        a = load_pie("train", tte=(lo, hi)) + load_pie("val", tte=(lo, hi)); b = load_pie("test", tte=(lo, hi))
        Xa, ya = matrix(a, final_cols); Xb, yb = matrix(b, final_cols)
        m = model().fit(Xa, ya)
        res["horizon"][f"{lo / 30:.1f}-{hi / 30:.1f}s"] = scores(yb, m.predict_proba(Xb)[:, 1])
        print("horizon", lo, hi, res["horizon"][f"{lo / 30:.1f}-{hi / 30:.1f}s"])
    pickle.dump(dict(model=final, cols=final_cols), open(os.path.join(OUT, "crosscast_model.pkl"), "wb"))
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
