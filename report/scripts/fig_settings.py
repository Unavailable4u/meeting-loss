"""Figures of Study 4 (settings) and Study 5 (deep supervision on CIFAR-10): figures/fig_set_forest.pdf, fig_set_cifar_selective.pdf, fig_ds_tunings.pdf.

Computed from results/processed/*.csv (written by the analysis scripts of the repository from the raw logs). Run: python fig_settings.py
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style

style.setup()
REPO = pathlib.Path(__file__).resolve().parents[2]
PROC = REPO / "results" / "processed"
OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"


def rd(name):
    return pd.read_csv(PROC / f"{name}.csv")


def cell(df, group, t, prefix="flops_change_vs_A_", lo="lo_vs_A_", hi="hi_vs_A_", reached=None):
    r = df[df.group == group].iloc[0]
    n_reach = int(r[f"n_reached_{t}"]) if reached is None else reached
    return float(r[f"{prefix}{t}"]), float(r[f"{lo}{t}"]), float(r[f"{hi}{t}"]), n_reach, int(r["n"])


def collect():
    """(setting, family) -> dict(point, lo, hi, reached, n, tier) at the higher target, change in FLOPs-to-target against the tuned baseline."""
    out = {}
    h1, h6, v3 = rd("final_H1"), rd("final_H6"), rd("prereg_v3")
    # MNIST (confirmatory): target 0.975 rows of the final tables
    def mn(df, g):
        r = df[(df.group == g) & (df.target == 0.975)].iloc[0] if "target" in df and g in set(df.group) and (df.target == 0.975).any() else None
        return r
    r = h1[(h1.group == "D") & (h1.target.round(3) == 0.975)].iloc[0]
    out[("MNIST", "D")] = dict(point=r.pct_change_vs_ref, lo=r.pct_lo, hi=r.pct_hi, reached=20, n=20, tier="C")
    r = h6[(h6.group == "B") & (h6.target.round(3) == 0.975)].iloc[0]
    out[("MNIST", "B")] = dict(point=r.pct_change_vs_ref, lo=r.pct_lo, hi=r.pct_hi, reached=20, n=20, tier="C")
    r = v3[(v3.group == "S20w0") & (v3.target.round(3) == 0.975)].iloc[0]
    out[("MNIST", "S")] = dict(point=r.vs_A1_pct, lo=r.vs_A1_lo, hi=r.vs_A1_hi, reached=20, n=20, tier="C")
    # Fashion-MNIST: selective and shallow comparison confirmed (prereg-v4); B and D exploratory (setting study 1)
    v4 = rd("prereg_v4")
    r = v4[(v4.group == "S30") & (v4.target == 0.89)].iloc[0]
    out[("Fashion-MNIST", "S")] = dict(point=r.vs_A_pct, lo=r.vs_A_lo, hi=r.vs_A_hi, reached=20, n=20, tier="C")
    f1 = rd("setting_f1")
    for fam, g in (("B", "B"), ("D", "D")):
        p, lo, hi, k, n = cell(f1, g, "0.89")
        out[("Fashion-MNIST", fam)] = dict(point=p, lo=lo, hi=hi, reached=k, n=n, tier="E")
    # deep MLP with SGD (exploratory)
    dc = rd("deep_c1")
    for fam, g in (("S", "S"), ("B", "B"), ("D", "D")):
        p, lo, hi, k, n = cell(dc, g, "0.97")
        out[("Deep MLP, SGD", fam)] = dict(point=p, lo=lo, hi=hi, reached=k, n=n, tier="E")
    # CIFAR-10 pixels
    g1 = rd("setting_g1")
    for fam, g in (("S", "S30"), ("D", "D")):
        p, lo, hi, k, n = cell(g1, g, "0.535")
        out[("CIFAR-10 pixels", fam)] = dict(point=p, lo=lo, hi=hi, reached=k, n=n, tier="E")
    v6 = rd("prereg_v6")
    r = v6[(v6.group == "H16") & v6.pct.notna()].sort_values("target").iloc[1]
    out[("CIFAR-10 pixels", "B")] = dict(point=r.pct, lo=r.lo, hi=r.hi, reached=20, n=20, tier="C")
    # CIFAR-10 small CNN
    h1c = rd("setting_h1")
    for fam, g in (("S", "S30"), ("D", "D")):
        p, lo, hi, k, n = cell(h1c, g, "0.635")
        out[("CIFAR-10 CNN", fam)] = dict(point=p, lo=lo, hi=hi, reached=k, n=n, tier="E")
    r = v6[(v6.group == "H17") & v6.pct.notna()].sort_values("target").iloc[1]
    out[("CIFAR-10 CNN", "B")] = dict(point=r.pct, lo=r.lo, hi=r.hi, reached=20, n=20, tier="C")
    return out


FAM = (("S", "selective backward pass", style.OI["blue"], "o"), ("B", "deep supervision", style.OI["sky"], "s"),
       ("D", "meeting loss", style.OI["vermillion"], "D"))
SETTINGS = ("MNIST", "Fashion-MNIST", "Deep MLP, SGD", "CIFAR-10 pixels", "CIFAR-10 CNN")


def fig_forest():
    data = collect()
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    ypos, labels = [], []
    y = 0
    for si, s in enumerate(SETTINGS):
        for fi, (fam, flab, col, mk) in enumerate(FAM):
            d = data.get((s, fam))
            if d is None:
                y += 1
                continue
            if d["reached"] < 0.5 * d["n"]:
                ax.plot(0, y, marker="x", color=col, ms=7, mew=1.6, ls="", zorder=5)
                ax.text(3, y, f"does not reach the target ({d['reached']}/{d['n']} seeds)", va="center", fontsize=7.5, color="#444444")
            else:
                filled = d["tier"] == "C"
                ax.plot([d["lo"], d["hi"]], [y, y], color=col, lw=1.6, solid_capstyle="butt")
                ax.plot(d["point"], y, marker=mk, color=col, ms=6, mfc=col if filled else "white", mew=1.4, ls="", zorder=5)
                ax.text(max(d["hi"], d["point"]) + 3, y, f"{d['point']:+.0f}%", va="center", fontsize=7.5, color="#444444")
            y += 1
        y += 0.7
        ypos.append(y - 0.7 - 1.5)
        labels.append(s)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(-65, 130)
    ax.set_xlabel("change in FLOPs-to-target against the tuned baseline at the higher target (%); negative is cheaper")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker=mk, color=col, ls="", ms=6, label=flab) for _, flab, col, mk in FAM]
    handles += [Line2D([], [], marker="o", color="#555555", mfc="#555555", ls="", ms=6, label="confirmatory (filled)"),
                Line2D([], [], marker="o", color="#555555", mfc="white", mew=1.4, ls="", ms=6, label="exploratory (open)"),
                Line2D([], [], marker="x", color="#555555", ls="", ms=7, mew=1.6, label="target not reached")]
    style.legend_below(ax, handles=handles, ncol=3, y=-0.17)
    fig.savefig(OUT / "fig_set_forest.pdf")
    plt.close(fig)


def fig_cifar_selective():
    g1, g2, h1 = rd("setting_g1"), rd("setting_g2"), rd("setting_h1")
    acc = lambda df, g: float(df[df.group == g].iloc[0]["mean_final_acc"])
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=False)
    ax = axs[0]
    fr = [0.2, 0.3, 0.5, 0.7, 1.0]
    top = [acc(g2, "S20w0"), acc(g1, "S30"), acc(g1, "S50"), acc(g2, "S70"), acc(g1, "A")]
    ax.plot(fr, top, "o-", color=style.OI["blue"], label="highest-loss rows")
    ax.plot([0.3], [acc(g2, "R30")], "s", color=style.OI["grey"], ms=7, label="random rows (same cost)")
    ax.plot([0.3], [acc(g2, "S30w100")], "^", color=style.OI["orange"], ms=6, label="highest-loss rows, 100 warm-up steps")
    ax.annotate("", xy=(0.3, acc(g2, "R30")), xytext=(0.3, acc(g1, "S30")), arrowprops=dict(arrowstyle="<->", color="#444444", lw=0.9))
    ax.text(0.36, 0.29, "+15.8 pts", fontsize=7.5, color="#444444")
    ax.set_xlabel("kept fraction of rows"); ax.set_ylabel("final validation accuracy"); ax.set_ylim(0.05, 0.6)
    ax.set_title("CIFAR-10 pixels, MLP", fontsize=9)
    style.panel_label(ax, "(a)", -0.16)
    ax = axs[1]
    fr = [0.3, 0.5, 1.0]
    top = [acc(h1, "S30"), acc(h1, "S50"), acc(h1, "A")]
    ax.plot(fr, top, "o-", color=style.OI["blue"], label="highest-loss rows")
    ax.plot([0.3], [acc(h1, "R30")], "s", color=style.OI["grey"], ms=7, label="random rows (same cost)")
    ax.annotate("", xy=(0.3, acc(h1, "R30")), xytext=(0.3, acc(h1, "S30")), arrowprops=dict(arrowstyle="<->", color="#444444", lw=0.9))
    ax.text(0.36, 0.40, "+20.8 pts", fontsize=7.5, color="#444444")
    ax.set_xlabel("kept fraction of rows"); ax.set_ylim(0.3, 0.7)
    ax.set_title("CIFAR-10 images, small CNN", fontsize=9)
    style.panel_label(ax, "(b)", -0.16)
    h, l = axs[0].get_legend_handles_labels()
    fig = axs[0].figure
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_set_cifar_selective.pdf")
    plt.close(fig)


def fig_ds_tunings():
    d = rd("prereg_v6")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, key, tgt, name in ((axs[0], "G", 0.535, "CIFAR-10 pixels, MLP (0.535)"), (axs[1], "C", 0.635, "CIFAR-10 images, CNN (0.635)")):
        for arm, col, x0 in (("A", style.OI["black"], 0), ("B", style.OI["sky"], 1)):
            ys = []
            for i in (1, 2, 3):
                r = d[(d.group == f"{key}_{arm}{i}") & (d.target.round(3) == tgt)].iloc[0]
                ys.append(r.mean_gflops)
                ax.plot(x0 + (i - 2) * 0.12, r.mean_gflops, "o", color=col, ms=6.5)
                ax.text(x0 + (i - 2) * 0.12, r.mean_gflops + 28, f"{arm}{i}", ha="center", fontsize=7, color=col)
                if r.n_reached < 20:
                    ax.text(x0 + (i - 2) * 0.12, r.mean_gflops - 45, f"{int(r.n_reached)}/20", ha="center", fontsize=6.5, color="#aa0000")
            ax.hlines(np.median(ys), x0 - 0.3, x0 + 0.3, color=col, lw=1.2, ls="--")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["baseline (A)", "deep supervision (B)"]); ax.set_xlim(-0.6, 1.6)
        ax.margins(y=0.18)
        ax.set_title(name, fontsize=9)
    axs[0].set_ylabel("mean GFLOPs to the target (20 seeds)")
    style.panel_label(axs[0], "(a)", -0.16); style.panel_label(axs[1], "(b)", -0.1)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ds_tunings.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_forest(); fig_cifar_selective(); fig_ds_tunings()
    print("wrote fig_set_forest.pdf, fig_set_cifar_selective.pdf, fig_ds_tunings.pdf")
