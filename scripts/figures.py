"""Result figures for the README, idea submission and deck (static PNG, light surface)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "outputs", "metrics.json")))
OUT = os.path.join(ROOT, "docs", "img")
S1, S2, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})


def ablation():
    names = ["motion", "motion+scene", "motion+cues", "all"]
    labels = ["Motion and distance", "+ scene and map", "+ attention cues", "All (product)"]
    auc = [R["benchmark"][n]["auc"] for n in names]; f1 = [R["benchmark"][n]["f1"] for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
    y = range(len(names))[::-1]
    ax.barh([i + 0.2 for i in y], auc, 0.36, color=S1, label="AUC")
    ax.barh([i - 0.2 for i in y], f1, 0.36, color=S2, label="F1")
    for i, a, f in zip(y, auc, f1):
        ax.text(a + 0.004, i + 0.2, f"{a:.3f}", va="center", fontsize=9, color=TXT)
        ax.text(f + 0.004, i - 0.2, f"{f:.3f}", va="center", fontsize=9, color=TXT)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, color=TXT)
    ax.set_xlim(0.6, 1.0); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("What each group of signs adds (PIE test, 1-2 s ahead)", loc="left", color=TXT, fontsize=12, pad=22)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.62, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ablation.png")); plt.close(fig)


def horizon():
    ks = list(R["horizon"]); mid = [ (float(k.split("-")[0]) + float(k.split("-")[1][:-1])) / 2 for k in ks]
    auc = [R["horizon"][k]["auc"] for k in ks]; f1 = [R["horizon"][k]["f1"] for k in ks]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
    ax.plot(mid, auc, color=S1, lw=2, marker="o", ms=6); ax.plot(mid, f1, color=S2, lw=2, marker="o", ms=6)
    ax.text(mid[-1] + 0.05, auc[-1], "AUC", color=TXT, va="center"); ax.text(mid[-1] + 0.05, f1[-1], "F1", color=TXT, va="center")
    for x, a, f in zip(mid, auc, f1):
        ax.text(x, a + 0.012, f"{a:.2f}", ha="center", fontsize=9, color=TXT); ax.text(x, f - 0.03, f"{f:.2f}", ha="center", fontsize=9, color=TXT)
    ax.set_xticks(mid); ax.set_xticklabels([k.replace("-", "–") for k in ks])
    ax.set_xlabel("Warning given this long before the person steps out"); ax.set_ylim(0.7, 1.02); ax.set_xlim(0.5, 2.9)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("How early the crossing can be predicted (PIE test)", loc="left", color=TXT, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "horizon.png")); plt.close(fig)


def importance():
    names = {"v_lat_in": "Moving towards the road centre", "light_red": "Red light visible", "loom": "Getting closer (box growing)",
             "designated": "Designated crossing", "cx_off": "Distance from road centre (in image)", "jitter": "Unsteady movement",
             "lanes": "Number of lanes", "walk_frac": "Walking (vs standing)", "signal": "Signalised location", "h": "Box height",
             "dist_m": "Distance to vehicle", "v_y": "Vertical motion", "light_green": "Green light visible", "aspect": "Body aspect"}
    imp = [x for x in R["importance"] if x[1] > 0][:10][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    ax.barh(range(len(imp)), [v for _, v in imp], 0.6, color=S1)
    for i, (_, v) in enumerate(imp):
        ax.text(v + 0.0006, i, f"{v:.3f}", va="center", fontsize=9, color=TXT)
    ax.set_yticks(range(len(imp))); ax.set_yticklabels([names.get(k, k) for k, _ in imp], color=TXT)
    ax.set_xlabel("Drop in AUC when the feature is shuffled"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Signs the model relies on most", loc="left", color=TXT, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "importance.png")); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ablation(); horizon(); importance()
