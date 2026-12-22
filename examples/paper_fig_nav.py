"""Paper figure: goals vs unique packets per fleet size (Navigation section).

Reads the figure data used by the results page (nav_fig_data.json) and writes vector PDFs:
  nav_pareto_1x4.pdf  full text width (figure*), one panel per fleet size
  nav_pareto_2x2.pdf  2x2 grid
Series get distinct markers as well as colors, so the figure survives grayscale printing.

usage: python examples/paper_fig_nav.py <nav_fig_data.json> <out_dir>
"""
import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a9099", "axes.linewidth": 0.6, "xtick.color": "#4a4f57", "ytick.color": "#4a4f57",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#e3e7ec", "grid.linewidth": 0.6,
})
C_LAT, C_CTG, C_MPC, C_TXT = "#257de0", "#f47230", "#00b894", "#1d2127"
OFF_FRAC = 0.75     # MPC settings below this fraction of A*'s goals are pinned to the left edge


def panel(ax, pts, N, show_c=True):
    base = next(p for p in pts if p["s"] == "astar")
    gmin = OFF_FRAC * base["g"]
    vis = [p for p in pts if p["g"] >= gmin]
    off = [p for p in pts if p["g"] < gmin]
    g = [p["g"] for p in vis]
    gp = (max(g) - min(g)) or 1
    xlo, xhi = min(g) - 0.06 * gp, max(g) + 0.16 * gp     # room on the right for the c=80/160 labels
    ax.grid(True, axis="y", zorder=0)

    # MPC Optuna settings: non-dominated ones joined by a dashed line
    mv = [p for p in vis if p["s"] == "mpc"]
    front = sorted([a for a in mv if not any(b is not a and b["g"] >= a["g"] and b["p"] >= a["p"]
                                             and (b["g"] > a["g"] or b["p"] > a["p"]) for b in mv)],
                   key=lambda p: p["g"])
    if len(front) > 1:
        ax.plot([p["g"] for p in front], [p["p"] for p in front], ls=(0, (4, 3)), lw=1.1, color=C_MPC, zorder=2)
    ax.scatter([p["g"] for p in mv], [p["p"] for p in mv], marker="^", s=26, color=C_MPC,
               edgecolor="white", linewidth=0.6, zorder=4)
    for p in mv:
        if p.get("t") == 57:
            ax.annotate("tuned", (p["g"], p["p"]), xytext=(4, -9), textcoords="offset points",
                        fontsize=6.5, color=C_TXT)
    # pinned (off-scale) MPC settings: hollow left-pointing markers at the left edge
    if off:
        ax.scatter([xlo] * len(off), [p["p"] for p in off], marker="<", s=26, facecolor="white",
                   edgecolor=C_MPC, linewidth=0.9, zorder=5, clip_on=False)

    for s, col, mk in (("ctg", C_CTG, "s"), ("lat", C_LAT, "o")):
        line = sorted([p for p in pts if p["s"] == s], key=lambda p: p["c"])
        ax.plot([p["g"] for p in line], [p["p"] for p in line], color=col, lw=1.4, zorder=3)
        ax.scatter([p["g"] for p in line], [p["p"] for p in line], marker=mk, s=22 if mk == "o" else 18,
                   color=col, edgecolor="white", linewidth=0.6, zorder=6)
        if s == "lat" and show_c:
            for p in line:
                off_pt, ha = {5: ((4, 4), "left"), 80: ((5, 2), "left"), 160: ((5, -7), "left")}.get(p["c"], ((-4, 4), "right"))
                ax.annotate(f"c={p['c']}", (p["g"], p["p"]), xytext=off_pt, textcoords="offset points",
                            ha=ha, fontsize=6.3, color=C_TXT)

    ax.scatter([base["g"]], [base["p"]], marker="o", s=26, facecolor="white", edgecolor=C_TXT,
               linewidth=1.1, zorder=7)
    ax.set_xlim(xlo, xhi)
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.set_title(f"{N} rovers", loc="left", color=C_TXT)


def legend_handles():
    from matplotlib.lines import Line2D
    return [
        Line2D([], [], color=C_LAT, lw=1.4, marker="o", ms=4, mec="white", label="Radio-map A* ($c$ sweep)"),
        Line2D([], [], color=C_CTG, lw=1.4, marker="s", ms=3.6, mec="white", label="Cost-to-go MPC ($c$ sweep)"),
        Line2D([], [], color=C_MPC, lw=1.1, ls=(0, (4, 3)), marker="^", ms=4.5, mec="white",
               label="MPC (Optuna Pareto settings)"),
        Line2D([], [], color=C_TXT, lw=0, marker="o", ms=4.5, mfc="white", mew=1.1, label="A* (no radio)"),
    ]


def main(src, out):
    data = json.load(open(src))
    Ns = ["3", "7", "10", "15"]
    os.makedirs(out, exist_ok=True)

    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.15))
    for i, (ax, N) in enumerate(zip(axs, Ns)):
        panel(ax, data[N], N, show_c=True)
        ax.set_xlabel("Goals per episode")
        if i == 0:
            ax.set_ylabel("Unique packets delivered")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    fig.savefig(os.path.join(out, "nav_pareto_1x4.pdf"))
    fig.savefig(os.path.join(out, "nav_pareto_1x4.png"), dpi=200)

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
    for i, (ax, N) in enumerate(zip(axs.flat, Ns)):
        panel(ax, data[N], N)
        if i >= 2:
            ax.set_xlabel("Goals per episode")
        if i % 2 == 0:
            ax.set_ylabel("Unique packets delivered")
    fig.legend(handles=legend_handles(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "nav_pareto_2x2.pdf"))
    fig.savefig(os.path.join(out, "nav_pareto_2x2.png"), dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
