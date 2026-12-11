"""LaTeX table bodies for the chapters on the other settings (Study 4) and on deep supervision (Study 5): tables/tab_set_*.tex, tab_ds_*.tex.

Computed from results/processed/*.csv, which the analysis scripts of the repository write from the raw logs (setting_*.csv, deep_c1.csv, mnet_mn1.csv,
prereg_v4.csv, prereg_v5.csv, prereg_v6.csv); nothing is typed by hand except the row labels. Run: python make_tables_settings.py
"""
import pathlib
import re

import pandas as pd
import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
PROC = REPO / "results" / "processed"
OUT = pathlib.Path(__file__).resolve().parents[1] / "tables"
NR = r"\textit{n.r.}"  # target not reached in any seed: the FLOPs change is a cost of whole runs, not a saving


def write(name, lines):
    text = "\n".join(lines)
    text = re.sub(r"\$([+-])\$(\d+\.\d)", r"$\1\2$", text).rstrip()
    if text.endswith("\\\\"):
        text = text[:-2].rstrip()
    (OUT / name).write_text(text + "\n")


def sg(v):
    return f"$+{v:.1f}$" if v >= 0 else f"$-{abs(v):.1f}$"


def chg(p, lo, hi):
    return f"{sg(p)} [{sg(lo)}, {sg(hi)}]"


def read(name):
    return pd.read_csv(PROC / f"{name}.csv")


def isnum(x):
    return x == x and x is not None


# ----------------------------------------------------------------------------------------------------------- generic per-setting table
def setting_rows(df, targets, labels, with_acc=True):
    """Rows: label, final accuracy, then per target: reached, change against A with interval (n.r. when no seed reached the target)."""
    lines = []
    for g, lab in labels.items():
        r = df[df.group == g]
        if r.empty:
            continue
        r = r.iloc[0]
        cells = [lab, f"{r['mean_final_acc']:.4f}"]
        for t in targets:
            nr = int(r[f"n_reached_{t}"])
            n = int(r["n"])
            col = f"flops_change_vs_A_{t}"
            if g == "A":
                cell = "--"
            elif nr == 0:
                cell = NR
            elif col in r and isnum(r[col]):
                cell = chg(r[col], r[f"lo_vs_A_{t}"], r[f"hi_vs_A_{t}"])
            else:
                cell = "--"
            cells += [f"{nr}/{n}", cell]
        lines.append(" & ".join(cells) + " \\\\")
    return lines


def table_fmnist_explore():
    f1, f2 = read("setting_f1"), read("setting_f2")
    d = pd.concat([f1, f2[~f2.group.isin(f1.group)]], ignore_index=True)
    labels = {"A": "A (tuned baseline)", "A2": "A2 (second tuning of A)", "S": "S (tuned shallow network)", "SBT": "SBT (Selective-Backprop, tuned)",
              "B": "B (deep supervision)", "D": "D (meeting loss)", "S20": "S20 (20\\% of the rows, A's hyper-parameters)",
              "S30": "S30 (30\\%)", "S50": "S50 (50\\%)", "S30w100": "S30, 100 warm-up steps", "S20w100": "S20, 100 warm-up steps",
              "R20": "R20 (20\\% at random)", "TS20": "TS20 (20\\%, own tuning)", "TS50": "TS50 (50\\%, own tuning)"}
    write("tab_set_fmnist_explore.tex", setting_rows(d, ("0.885", "0.89"), labels))


def table_fmnist_confirm():
    d = read("prereg_v4")
    lines = []
    labels = {"A": "A (tuned baseline)", "S30": "S30 (primary)", "S": "S (tuned shallow network)", "SBT": "SBT (Selective-Backprop, tuned)",
              "A2": "A2 (second tuning of A)", "S50": "S50 (descriptive)", "S20": "S20 (descriptive)"}
    for g, lab in labels.items():
        a, b = d[(d.group == g) & (d.target == 0.885)].iloc[0], d[(d.group == g) & (d.target == 0.89)].iloc[0]
        cells = [lab]
        for r in (a, b):
            cells.append(f"{r['mean_gflops']:.1f}")
            cells.append(f"{int(r['n_reached'])}/20")
            cells.append("--" if g == "A" else chg(r["vs_A_pct"], r["vs_A_lo"], r["vs_A_hi"]))
        cells.append(f"{a['final_acc']:.4f}")
        lines.append(" & ".join(cells) + " \\\\")
    write("tab_set_fmnist_confirm.tex", lines)


def table_deep():
    d = read("deep_c1")
    labels = {"A": "A (tuned baseline)", "A2": "A2 (second tuning of A)", "S": "S (selective, 30\\% of the rows)", "M": "M (meeting network, equal-cost node)",
              "B": "B (deep supervision)", "D": "D (meeting loss)"}
    write("tab_set_deep.tex", setting_rows(d, ("0.95", "0.97"), labels))


def table_cifar_mlp():
    g1, g2 = read("setting_g1"), read("setting_g2")
    d = pd.concat([g1, g2], ignore_index=True)
    labels = {"A": "A (tuned baseline)", "A2": "A2 (second tuning of A)", "S": "S (tuned shallow network)", "B": "B (deep supervision)", "D": "D (meeting loss)",
              "S30": "S30 (30\\% of the rows by loss)", "S50": "S50 (50\\%)", "S70": "S70 (70\\%)", "S30w100": "S30, 100 warm-up steps",
              "S20w0": "S20 (20\\%, no warm-up)", "TS30": "TS30 (30\\%, own tuning)", "R30": "R30 (30\\% at random)", "SBT": "SBT (Selective-Backprop, tuned)",
              "M1m": "M1m (meeting network)", "M1f": "M1f (meeting network, forward readout)"}
    write("tab_set_cifar_mlp.tex", setting_rows(d, ("0.53", "0.535"), labels))


def table_cifar_cnn():
    d = read("setting_h1")
    labels = {"A": "A (tuned baseline)", "A2": "A2 (second tuning of A)", "B": "B (deep supervision)", "D": "D (meeting loss)",
              "S30": "S30 (30\\% of the rows by loss)", "S50": "S50 (50\\%)", "R30": "R30 (30\\% at random)"}
    write("tab_set_cifar_cnn.tex", setting_rows(d, ("0.63", "0.635"), labels))


def table_mnet():
    d = read("mnet_mn1")
    labels = {"A": "A (tuned baseline)", "S": "S (tuned shallow network)", "D": "D (meeting loss)", "M1m": "M1m (node 1, matching readout)",
              "M1f": "M1f (node 1, forward readout)", "M1t": "M1t (node 1, table of ten prototypes)", "M1h": "M1h (node 1, $\\pm1$ code)",
              "M1n": "M1n (node 1, noisy one-hot code)", "M2m": "M2m (node 2)", "M3m": "M3m (node 3)"}
    write("tab_set_mnet.tex", setting_rows(d, ("0.97", "0.975"), labels))


# ----------------------------------------------------------------------------------------------------------- the pre-registered verdicts
def table_hyp():
    v4, v5, v6 = read("prereg_v4"), read("prereg_v5"), read("prereg_v6")
    spec = [
        ("H11", v4, "H11", "Fashion-MNIST", "S30 against A", "tag prereg-v4", "margin 15\\%"),
        ("H12", v4, "H12", "Fashion-MNIST", "S30 against the tuned shallow net", "tag prereg-v4", "margin 10\\%"),
        ("H13", v4, "H13", "Fashion-MNIST", "S30 against tuned Selective-Backprop", "tag prereg-v4", "margin 15\\%"),
        ("H14", v5, "H14", "CIFAR-10 pixels, MLP", "B against A2 (better of two tunings)", "tag prereg-v5", "margin 5\\%"),
        ("H15", v5, "H15", "CIFAR-10, small CNN", "B against A2", "tag prereg-v5", "margin 5\\%"),
        ("H16", v6, "H16", "CIFAR-10 pixels, MLP", "B against A, pooled over 3 tunings per arm", "tag prereg-v6", "margin 5\\%"),
        ("H17", v6, "H17", "CIFAR-10, small CNN", "B against A, pooled over 3 tunings per arm", "tag prereg-v6", "margin 5\\%"),
    ]
    lines = []
    for h, d, key, setting, comp, tag, marg in spec:
        r = d[(d.group == key) & d.pct.notna()].sort_values("target")
        a, b = r.iloc[0], r.iloc[1]
        overall = a["overall"] if isinstance(a["overall"], str) else a["verdict"]
        lines.append(f"{h} & {setting} & {comp} & {marg} & {chg(a['pct'], a['lo'], a['hi'])} & {chg(b['pct'], b['lo'], b['hi'])} & \\textbf{{{overall}}} \\\\")
    write("tab_set_hyp.tex", lines)


# ----------------------------------------------------------------------------------------------------------- deep supervision on CIFAR-10
def table_ds_v5():
    d = read("prereg_v5")
    lines = []
    for key, name in (("G", "MLP on pixels"), ("C", "small CNN")):
        for g, lab in ((f"{key}_A2", "A2 (reference)"), (f"{key}_B", "B (deep supervision)"), (f"{key}_A", "A (first tuning, descriptive)")):
            a = d[(d.group == g) & d.mean_gflops.notna()].sort_values("target")
            r1, r2 = a.iloc[0], a.iloc[1]
            cells = [f"{name} -- {lab}" if g.endswith("_A2") else lab]
            for r in (r1, r2):
                cells.append(f"{r['mean_gflops']:.0f}")
                cells.append(f"{int(r['n_reached'])}/20")
                if g.endswith("_A2"):
                    cells.append("--")
                else:
                    cells.append(chg(r["vs_ref_pct"], r["vs_ref_lo"], r["vs_ref_hi"]))
            cells.append(f"{r1['final_acc']:.4f}")
            lines.append(" & ".join(cells) + " \\\\")
        if key == "G":
            lines.append("\\midrule")
    write("tab_ds_v5.tex", lines)


def table_ds_v6():
    d = read("prereg_v6")
    lines = []
    for key, name in (("G", "MLP on pixels"), ("C", "small CNN")):
        for arm in ("A", "B"):
            for i in (1, 2, 3):
                g = f"{key}_{arm}{i}"
                a = d[(d.group == g) & d.mean_gflops.notna()].sort_values("target")
                r1, r2 = a.iloc[0], a.iloc[1]
                lab = f"{name} -- {arm}{i}" if i == 1 else f"\\hspace{{1.2em}}{arm}{i}"
                lines.append(f"{lab} & {r1['mean_gflops']:.0f} & {int(r1['n_reached'])}/20 & {r2['mean_gflops']:.0f} & {int(r2['n_reached'])}/20 & {r1['final_acc']:.4f} \\\\")
        if key == "G":
            lines.append("\\midrule")
    write("tab_ds_matrix.tex", lines)

    lines = []
    for key, h, name in (("G", "H16", "MLP on pixels"), ("C", "H17", "small CNN")):
        r = d[(d.group == h) & d.pct.notna()].sort_values("target")
        a = d[(d.group == f"{h}_accuracy")].iloc[0]
        for k, t in zip(range(2), r.itertuples()):
            lines.append(f"{h} {name} & {t.target:g} & {chg(t.pct, t.lo, t.hi)} & [{sg(t.hier_lo)}, {sg(t.hier_hi)}] & {sg(t.median_change)} & "
                         f"{int(t.pairs)}/9 & {t.rank_p:.2f} & " + (f"{chg(a['pct'], a['lo'], a['hi'])}" if k == 0 else "") + " \\\\")
    write("tab_ds_pooled.tex", lines)


def table_tuned_settings():
    """Winners of the tunings of Studies 4 and 5 (configs/tuned/*.yaml)."""
    base = REPO / "configs" / "tuned"
    spec = [
        ("Fashion-MNIST", [("A", "t17_f_base"), ("A2", "t18_f_base"), ("B", "t17_f_deepsup"), ("D", "t17_f_meet"), ("S (shallow)", "t17_f_shallow"),
                          ("SBT", "t17_f_sb"), ("TS20", "t19_f_sel20"), ("TS50", "t19_f_sel50")]),
        ("Deep MLP, SGD", [("A", "t20_dp10_base"), ("A2", "t21_dp10_base"), ("B", "t20_dp10_deepsup"), ("D", "t20_dp10_meet"), ("S (selective 30\\%)", "t20_dp10_sel30"),
                           ("M", "t20_dp10_mn_fwd")]),
        ("CIFAR-10 pixels", [("A = A1", "t22_g_base"), ("A2", "t23_g_base"), ("A3", "t28_g_base"), ("B = B1", "t22_g_deepsup"), ("B2", "t26_g_deepsup"),
                             ("B3", "t27_g_deepsup"), ("D", "t22_g_meet"), ("TS30", "t22_g_sel30"), ("SBT", "t22_g_sb"), ("S (shallow)", "t22_g_shallow")]),
        ("CIFAR-10 CNN", [("A = A1", "t24_c_base"), ("A2", "t25_c_base"), ("A3", "t31_c_base"), ("B = B1", "t24_c_deepsup"), ("B2", "t29_c_deepsup"),
                          ("B3", "t30_c_deepsup"), ("D", "t24_c_meet")]),
    ]
    L = []
    for si, (setting, rows) in enumerate(spec):
        if si:
            L.append("\\midrule")
        for i, (name, f) in enumerate(rows):
            c = yaml.safe_load(open(base / f"{f}_two.yaml"))
            extra = []
            if c["arm"] == "deepsup":
                extra.append(f"$\\lambda_{{aux}}$={c['lam_aux']:.3f} ({c['aux_sched']})")
            elif c["arm"] == "meet":
                extra.append(f"$\\lambda_{{meet}}$={c['lam_meet']:.4f}, $\\lambda_{{inv}}$={c['lam_inv']:.2f}")
            elif c["arm"] == "selective":
                extra.append(f"kept {c['sel_frac']:.2f}, warm-up {c['sel_warmup']}")
            lab = (setting + " -- " + name) if i == 0 else "\\hspace{1.2em}" + name
            L.append(f"{lab} & {f.replace('_', '\\_')}\\_two & {c['act']} & {c['lr']:.2e} & {c['wd']:.2e} & {c['lr_schedule']} & {'; '.join(extra)} \\\\")
    write("tab_tuned_settings.tex", L)


def table_timing():
    """Measured time to target against FLOPs to target on MNIST (E-050): results/processed/timing_w1_1t.csv (loader included), _1t_preload.csv."""
    L = []
    for si, (lab, f) in enumerate([("Loader included", "timing_w1_1t"), ("Images in memory", "timing_w1_1t_preload")]):
        df = read(f)
        ch, pu = df[(df.comparison == "change") & (df.ref == "A1")], df[df.comparison == "per_update"]
        if si:
            L.append("\\midrule")
        for i, arm in enumerate(["S30", "S20w0", "SBT"]):
            c = {t: ch[(ch.arm == arm) & (ch.target == t)].iloc[0] for t in (0.97, 0.975)}
            ratio = pu[pu.arm == arm].iloc[0].ratio_to_A1
            cells = [chg(c[t].time_pct, c[t].time_lo, c[t].time_hi) for t in (0.97, 0.975)]
            cells += [chg(c[t].flops_pct, c[t].flops_lo, c[t].flops_hi) for t in (0.97, 0.975)]
            L.append(f"{lab if i == 0 else ''} & {arm} & " + " & ".join(cells) + f" & {ratio:.2f} \\\\")
    write("tab_timing.tex", L)


def table_wide():
    """Wider CNN on CIFAR-10 (E-051): results/processed/wide_j1.csv, four seeds."""
    df = read("wide_j1")
    lab = {"A": "A (baseline)", "B": "B (deep supervision)", "S30": "S30 (top 30\\% loss rows)", "R30": "R30 (random 30\\% rows)",
           "S30w100": "S30w100 (post-hoc)"}
    a = df[df.group == "A"].iloc[0]
    L = []
    for g in ["A", "B", "S30", "R30", "S30w100"]:
        r = df[df.group == g]
        if r.empty:
            continue
        r = r.iloc[0]
        cells = []
        for t in ("0.63", "0.635"):
            reached = int(r[f"reached_{t}"])
            gf = r[f"gflops_{t}"]
            if g == "A":
                cells.append(f"{gf:.0f} & {reached}/4 & --")
            elif reached == 0:
                cells.append(f"{NR} & {reached}/4 & {NR}")
            else:
                cells.append(f"{gf:.0f} & {reached}/4 & {sg(100 * (gf / a[f'gflops_{t}'] - 1))}" + ("$^\\dagger$" if reached < 4 else ""))
        L.append(f"{lab[g]} & {100 * r.final_val:.1f} & {100 * r.train_fit:.1f} & " + " & ".join(cells) + " \\\\")
    write("tab_wide.tex", L)


def table_sbnoise():
    """Selective-Backprop on the CIFAR-10 CNN and label noise on MNIST (E-052): results/processed/sb_cnn.csv, noise_mnist.csv."""
    df = read("sb_cnn")
    a = df[df.group == "A"].iloc[0]
    lab = {"A": "A (baseline)", "SB2": "Selective-Backprop, $\\beta=2$", "SB1": "Selective-Backprop, $\\beta=1$"}
    L = []
    for g in ["A", "SB2", "SB1"]:
        r = df[df.group == g].iloc[0]
        cells = []
        for t in ("0.63", "0.635"):
            gf, rc = r[f"gflops_{t}"], int(r[f"reached_{t}"])
            cells.append(f"{gf:.0f} & {rc}/4 & " + ("--" if g == "A" else sg(100 * (gf / a[f'gflops_{t}'] - 1)) + ("$^\\dagger$" if rc < 4 else "")))
        L.append(f"{lab[g]} & {100 * r.final_val:.1f} & {100 * r.keep_rate:.0f} & " + " & ".join(cells) + " \\\\")
    write("tab_sb_cnn.tex", L)
    dn = read("noise_mnist")
    lab = {"A": "A (baseline)", "S30": "S30 (top 30\\% loss rows)", "R30": "R30 (random 30\\% rows)"}
    L = []
    for p in (0.0, 0.2):
        base = dn[(dn.noise == p) & (dn.group == "A")].iloc[0]
        if p:
            L.append("\\midrule")
        for i, g in enumerate(["A", "S30", "R30"]):
            r = dn[(dn.noise == p) & (dn.group == g)].iloc[0]
            L.append(f"{('%.0f' % (100 * p)) + chr(92) + '%' if i == 0 else ''} & {lab[g]} & {100 * r.final_val:.1f} & {r.gflops_target:.0f} & " + ("--" if g == "A" else sg(100 * (r.gflops_target / base.gflops_target - 1))) + " \\\\")
    write("tab_noise.tex", L)


def table_rowloss():
    """Per-row loss study (E-053): results/processed/rowloss.csv, one row per checkpoint."""
    df = read("rowloss")
    def get(cond, metric, step):
        return float(df[(df.condition == cond) & (df.metric == metric) & (df.step == step)].value.iloc[0])
    L = []
    for st in sorted(df[df.metric == "jaccard"].step.unique()):
        L.append(f"{st} & {get('C', 'jaccard', st):.2f} & {get('C', 'spearman', st):.2f} & {100 * get('C', 'core_share', st):.1f} & "
                 f"{get('N10', 'recall', st):.2f} & {get('N10', 'precision', st):.2f} \\\\")
    write("tab_rowloss.tex", L)


def table_sbtuned():
    """Selective-Backprop tuned on the CNN (E-054, E-055): results/processed/setting_h1.csv (A), setting_h2.csv (SBT1, SBT2), setting_h3.csv (SBT2b, post hoc)."""
    h1, h2, h3 = read("setting_h1"), read("setting_h2"), read("setting_h3")
    a = h1[h1.group == "A"].iloc[0]
    L = [f"A (tuned baseline) & {int(a['n_reached_0.63'])}/10 & {int(a['n_reached_0.635'])}/10 & {100 * a.mean_final_acc:.1f} & "
         f"{a['mean_flops_0.63'] / 1e9:.0f} & -- & {a['mean_flops_0.635'] / 1e9:.0f} & -- \\\\"]
    for g, lab in (("SBT1", "SB, keep half ($\\beta=1$)"), ("SBT2", "SB, keep a third ($\\beta=2$)"),
                   ("SBT2b", "SB, a third, best trial (post hoc)")):
        r = (h3 if g == "SBT2b" else h2)[(h3 if g == "SBT2b" else h2).group == g].iloc[0]
        cell = lambda t: (f"{r[f'mean_flops_{t}'] / 1e9:.0f} & ${r[f'flops_change_vs_A_{t}']:+.0f}$ [${r[f'lo_vs_A_{t}']:+.0f}$, ${r[f'hi_vs_A_{t}']:+.0f}$]")
        L.append(f"{lab} & {int(r['n_reached_0.63'])}/10 & {int(r['n_reached_0.635'])}/10 & {100 * r.mean_final_acc:.1f} & {cell('0.63')} & {cell('0.635')} \\\\")
    write("tab_sbtuned.tex", L)


def main():
    table_fmnist_explore(); table_fmnist_confirm(); table_deep(); table_cifar_mlp(); table_cifar_cnn(); table_mnet(); table_hyp()
    table_ds_v5(); table_ds_v6(); table_tuned_settings(); table_timing(); table_wide(); table_sbnoise(); table_rowloss(); table_sbtuned()
    print("wrote", sorted(p.name for p in OUT.glob("tab_set_*.tex")) + sorted(p.name for p in OUT.glob("tab_ds_*.tex")))


if __name__ == "__main__":
    main()
