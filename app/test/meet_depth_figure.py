"""Report figure: squat depth from the meet camera. (a) ROC of the hip-below-knee margin for depth red cards vs good
squats, the project's YOLO margin and BlazePose's; (b) BlazePose's margin at the bottom, good squats vs depth red
cards, with the IPF line.

    python app/test/meet_depth_figure.py <rows.json from meet_depth_eval.py> <out.png>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

rows = json.load(open(sys.argv[1]))
y = np.array([r["red"] for r in rows])
yolo, near = np.array([r["yolo"] for r in rows]), np.array([r["near"] for r in rows])

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Inter", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8})

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), dpi=200, gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.32})
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)

# (a) ROC
a.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle=(0, (3, 3)))
a.text(0.62, 0.55, "chance", color=INK2, fontsize=8, rotation=38)
for v, name, col in ((yolo, "YOLO", BLUE), (near, "BlazePose", ORANGE)):
    fpr, tpr, _ = roc_curve(y, -v)                         # shallower = more likely a red card
    a.plot(fpr, tpr, color=col, linewidth=2, label=f"{name}  AUC {roc_auc_score(y, -v):.2f}", solid_capstyle="round")
a.set_xlim(0, 1)
a.set_ylim(0, 1)
a.set_aspect("equal")
a.set_xlabel("good squats flagged (false-positive rate)")
a.set_ylabel("depth red cards caught (true-positive rate)")
a.legend(loc="lower right", frameon=False, fontsize=8, handlelength=1.6)
a.set_title("a  Hip-below-knee margin, ROC", loc="left", fontsize=9.5, color=INK, fontweight="semibold")

# (b) BlazePose margin, share of each class per bin
bins = np.linspace(-1.0, 1.2, 12)
for lab, m, col in (("good squats", y == 0, BLUE), ("depth red cards", y == 1, ORANGE)):
    v = np.clip(near[m], bins[0] + 1e-6, bins[-1] - 1e-6)
    h, _ = np.histogram(v, bins)
    b.stairs(h / m.sum(), bins, color=col, linewidth=2, label=f"{lab} (n={m.sum()})")
top = b.get_ylim()[1] * 1.45
b.set_ylim(0, top)
b.axvline(0.07, color=INK, linewidth=1)
b.text(0.11, top * 0.97, "IPF line", fontsize=7.5, color=INK, va="top")
b.set_xlabel("hip below knee, thigh lengths (BlazePose, deepest frame)")
b.set_ylabel("share of squats")
b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
b.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.4, borderaxespad=0.2)
share = float(np.mean(near[y == 0] < 0.07))
b.set_title(f"b  {share:.0%} of good squats measure above the line", loc="left", fontsize=9.5, color=INK,
            fontweight="semibold")
fig.savefig(sys.argv[2], bbox_inches="tight", facecolor="white")
print(f"saved {sys.argv[2]}; good below the IPF line {share:.0%}, red {np.mean(near[y == 1] < 0.07):.0%}")
