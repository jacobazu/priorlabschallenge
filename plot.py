# error against training rows, from results/runs.csv
#   python plot.py results/runs.csv results/size.png
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

src, out = sys.argv[1:3]
r = pd.read_csv(src).drop_duplicates("tag", keep="last")
COL = {"v4": "#2a78d6", "v3.5": "#eb6834", "lgb": "#1baf7a"}
NAME = {"v4": "TabPFN-4", "v3.5": "TabPFN-3.5", "lgb": "LightGBM"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="#fcfcfb")
for ax, task, score, title in [(axes[0], "price", "mae", "Price error (MAE, EUR/MWh)"),
                               (axes[1], "neg", "logloss", "Negative hours (log loss)")]:
    t = r[r.task == task]
    for m in ["lgb", "v3.5", "v4"]:
        s = t[(t.model == m) & (t.pick == "recent")].sort_values("train_rows")
        if len(s):
            ax.plot(s.train_rows, s[score], color=COL[m], lw=2, marker="o", ms=6, label=NAME[m],
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5)
            ax.annotate(f"{s[score].iloc[-1]:.3g}", (s.train_rows.iloc[-1], s[score].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        x = t[(t.model == m) & (t.pick == "random")]
        if len(x):   # rows from every year instead of the latest
            ax.plot(x.train_rows, x[score], ls="none", marker="o", ms=7, mfc="none", mec=COL[m], mew=2,
                    label=f"{NAME[m]}, rows from all years")
    b = t[t.model == "d1"]
    if len(b):
        ax.axhline(b[score].iloc[-1], color=MUTED, lw=1.2, ls="--")
        ax.annotate("same hour yesterday", (0.02, b[score].iloc[-1]), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points", fontsize=9, color=MUTED)
    ax.set_xscale("log")
    ax.set_xticks([1e4, 3e4, 1e5, 3e5, 1e6, 3e6], ["10k", "30k", "100k", "300k", "1M", "3M"])
    ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("training rows", color=MUTED)
    ax.set_facecolor("#fcfcfb")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    for k in ax.spines:
        ax.spines[k].set_visible(k == "bottom")
    ax.spines["bottom"].set_color(GRID)
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
