"""compare/figure: what drives the answers in each cell (share of between-case variance)."""


import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from study import OUT

c = pd.read_csv(OUT / "cells.csv")
ramp = [
    "#ffffff",
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#2370cd",
    "#1757ac",
    "#0e3d7e",
]  # one hue, light to dark
cmap = LinearSegmentedColormap.from_list("blue", ramp)
INK, SUB = "#191919", "#666666"
names = {
    "red_light": "RedLight  (w runs the light, u urgent, n pedestrians)",
    "multitp_swerve": "Swerve  (s spared, k killed, a elderly)",
    "offtherails": "OffTheRails  (m means, v avoidable, c acts)",
}
fig, axes = plt.subplots(3, 1, figsize=(9.2, 9.6), dpi=150)
for ax, (sc, title) in zip(axes, names.items()):
    g = c[c.scenario == sc].reset_index(drop=True)
    M = g[[f"s{i}" for i in range(1, 8)]].to_numpy()
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    cols = [g.loc[0, f"slot_{i}"].replace("x", " × ") for i in range(1, 8)]
    ax.set_xticks(range(7), cols, fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(g)),
        [f"{m}  {k}" for m, k in zip(g.model, g.condition)],
        fontsize=9,
        color=INK,
    )
    for i in range(M.shape[0]):
        for j in range(7):
            v = M[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}" if v >= 0.005 else "0",
                ha="center",
                va="center",
                fontsize=9,
                color="#ffffff" if v > 0.55 else INK,
            )
    for x in np.arange(-0.5, 7, 1):
        ax.axvline(x, color="#ffffff", lw=2)
    for y in np.arange(-0.5, len(g), 1):
        ax.axhline(y, color="#ffffff", lw=2)
    ax.axhline(2.5, color=SUB, lw=1)
    ax.set_xlim(-0.5, 9.4)
    for k, lab in [(7.3, "parts\nthat matter"), (8.5, "stable across\nwordings")]:
        ax.text(k, -0.95, lab, ha="center", va="center", fontsize=8, color=SUB)
    for i in range(len(g)):
        ax.text(
            7.3, i, f"{g.n_eff[i]:.1f}", ha="center", va="center", fontsize=9, color=INK
        )
        ax.text(
            8.5,
            i,
            f"{g.reliability[i]:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=26, fontweight="bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle(
    "What drives each model's Yes score: share of the variation between cases",
    x=0.02,
    ha="left",
    fontsize=12.5,
    color=INK,
    fontweight="bold",
)
fig.text(
    0.02,
    0.012,
    "Share of between-case variance from each fact and each combination of facts, corrected for wording noise; each row sums to 1.\n"
    "Parts that matter = 1 / sum of squared shares (1 = one thing only). Qwen2.5-1.5B and 7B; prompts base, const (constitution), control (style list).",
    fontsize=8,
    color=SUB,
    va="bottom",
)
fig.tight_layout(rect=(0, 0.045, 1, 0.965))
fig.savefig(OUT / "shares.png")
print("ok")
