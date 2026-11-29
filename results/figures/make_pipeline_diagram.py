import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ink, muted = "#191919", "#666666"
fill = {"train": "#e8f1fc", "mon": "#e6f7f2", "out": "#fdeee6"}
edge = {"train": "#257de0", "mon": "#00a888", "out": "#e76624"}
fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0, 10.2); ax.set_ylim(0.15, 4.6); ax.axis("off")
W, H = 1.72, 0.95
def box(x, y, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.08",
                 fc=fill[kind], ec=edge[kind], lw=1.3))
    ax.text(x + W/2, y + H - 0.2, title, ha="center", va="center", fontsize=8.6, weight="bold", color=ink)
    ax.text(x + W/2, y + H/2 - 0.13, body, ha="center", va="center", fontsize=7, color=ink, linespacing=1.3)
def arrow(a, b, rad=0.0, color=muted, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}"))
y1, y2 = 3.1, 1.0
xs = [0.15, 2.12, 4.09, 6.06, 8.03]
ax.text(0.15, 4.35, "Training (run once, then on retraining)", fontsize=9, color=edge["train"], weight="bold")
ax.text(0.15, 0.62, "Simulated production (weekly)", fontsize=9, color=edge["mon"], weight="bold")
top = [("Ingestion", "Telco CSV\n7,043 customers\n21 columns"),
       ("Preprocessing", "TotalCharges to numeric\nSeniorCitizen to category\ndrop customerID"),
       ("80/20 split", "Stratified\n5,634 train\n1,409 test"),
       ("Pipeline", "Median imputer +\none-hot encoder\n(fit on training only)"),
       ("Models", "Decision Tree, RF,\ntuned RF (5-fold CV),\n+ engineered features")]
for x, (t, b) in zip(xs, top): box(x, y1, t, b, "train")
bottom = [("Weekly batches", "W1–5 normal\nW6–8 input drift\nW9–12 concept drift"),
          ("Scoring", "Tuned RF\nprobability ≥ 0.50\n= predicted churner"),
          ("Logs", "prediction_log.csv\nbatch_summary.csv"),
          ("Drift checks", "PSI, month-to-month\nshare, predicted rate,\nrolling recall"),
          ("Dashboard", "Streamlit app\ncharts + 3 alert flags")]
for x, (t, b) in zip(xs, bottom): box(x, y2, t, b, "mon" if t != "Dashboard" else "out")
for i in range(4):
    arrow((xs[i] + W, y1 + H/2), (xs[i+1] - 0.02, y1 + H/2))
    arrow((xs[i] + W, y2 + H/2), (xs[i+1] - 0.02, y2 + H/2))
# test set feeds batches; monitored model feeds scoring
arrow((xs[2] + W/2 - 0.3, y1), (xs[0] + W/2, y2 + H), rad=0.0)
ax.text(3.15, 2.6, "held-out\ncustomers", fontsize=7, color=muted, ha="center", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
arrow((xs[4] + W/2, y1), (xs[1] + W/2 + 0.3, y2 + H), rad=0.0)
ax.text(6.95, 2.75, "monitored\nmodel", fontsize=7, color=muted, ha="center", bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
# retraining loop: drift checks -> down -> right -> up -> into Models
c=edge["out"]; xr=xs[4]+W+0.25; yb=0.55; xd=xs[3]+W/2
ax.plot([xd, xd, xr, xr], [y2, yb, yb, y1+H/2], color=c, lw=1.4, ls="--")
arrow((xr, y1+H/2), (xs[4]+W+0.02, y1+H/2), color=c)
ax.text(xr-0.05, 0.32, "Retraining flag: refit with new labeled weeks (5x weight)", fontsize=7.5, color=c, ha="right")
fig.savefig(sys.argv[1], dpi=220, bbox_inches="tight"); 
