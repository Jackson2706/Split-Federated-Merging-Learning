#!/usr/bin/env python3
"""Pareto panel for the end-to-end merge-rule runs: final-round test top-1 vs MB per round.

    pareto_e2e.py --root results/misfp/merge_ablation

Reads e2e/runs.csv (written by e2e_collect.py). One marker per finished run (seed), a larger marker
with error bars (SD over seeds) per setting x rule. Missing runs are not drawn.

NOTE: the task asked to add this as a panel of `pareto.py`, but no pareto.py exists in this
repository (searched all tracked files); this is a standalone script instead. Import `panel(ax, df)`
into an existing figure script to use it as an extra panel.
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {"kl_greedy": "#009E73", "delta_greedy": "#0072B2", "random": "#999999", "drop_smallest": "#D55E00"}
LABEL = {"kl_greedy": r"$\kappa$-greedy (MiSFP)", "delta_greedy": r"$\Delta$-greedy", "random": "random", "drop_smallest": "drop smallest"}
MARK = {"S1": "o", "S2": "s", "S3": "^"}
SETTING = {"S1": "S1 default caps", "S2": "S2 client budget 2.0", "S3": "S3 edge-out cap 2"}


def panel(ax, df):
    ok = df[df.status == "ok"]
    if ok.empty:
        ax.text(0.5, 0.5, "missing: no finished end-to-end runs", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    for (st, rule), g in ok.groupby(["setting", "rule"]):
        ax.scatter(g.MB_per_round, g.acc, s=14, marker=MARK[st], color=COLOR[rule], alpha=0.35, lw=0)
        ax.errorbar(g.MB_per_round.mean(), g.acc.mean(), yerr=g.acc.std(ddof=1) if len(g) > 1 else None,
                    fmt=MARK[st], ms=7, color=COLOR[rule], mec="black", mew=0.6, capsize=2, lw=1)
    ax.set_xlabel("communication per round (MB)")
    ax.set_ylabel("final-round test top-1 (%)")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h1 = [plt.Line2D([], [], marker="o", ls="", color=COLOR[r], label=LABEL[r]) for r in COLOR if r in set(ok.rule)]
    h2 = [plt.Line2D([], [], marker=MARK[s], ls="", color="#555", label=SETTING[s]) for s in MARK if s in set(ok.setting)]
    ax.legend(handles=h1 + h2, fontsize=7.5, frameon=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.root, "e2e", "runs.csv"))
    fig, ax = plt.subplots(figsize=(5.2, 3.8), constrained_layout=True)
    panel(ax, df)
    fig.savefig(os.path.join(a.root, "figE2E_pareto.pdf"))
    print("wrote", os.path.join(a.root, "figE2E_pareto.pdf"))
