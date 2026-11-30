#!/usr/bin/env python3
"""Tables, figures and summary numbers for the offline merge-rule study.

Reads ONLY the raw CSVs written by offline_study.py (results.csv, determinism.csv, pairs.csv,
instances.csv, mixtures.pt) under <root>/synthetic and <root>/real, and writes:

    table_A.csv / table_A.tex        Table A (blocks: synthetic / real, all m and m>=2)
    table_spearman.csv / .tex        pair score (Delta) vs actual KL increase
    figB_cdf.pdf, figC_ratio.pdf     Figures B and C
    failure_cases.md                 three worst delta_greedy instances per data kind
    offline_numbers.json             every number quoted in OFFLINE_SUMMARY.md
    OFFLINE_SUMMARY.md               tables + auto-filled five-sentence reading

No number is typed in by hand. A missing input (e.g. the real run failed) is reported as missing.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

RULES = ["delta_greedy", "kl_greedy", "random", "drop_smallest", "exhaustive_kl", "exhaustive_j"]
LABEL = {"delta_greedy": r"$\Delta$-greedy", "kl_greedy": r"$\kappa$-greedy (MiSFP)",
         "random": "random", "drop_smallest": "drop smallest",
         "exhaustive_kl": r"exhaustive ($\mathrm{KL}$)", "exhaustive_j": r"exhaustive ($J$)"}
# legend names for figures (no code identifiers)
FIGLABEL = {"delta_greedy": r"$\Delta$-greedy", "kl_greedy": r"$\kappa$-greedy (MiSFP)", "random": "random (mean of 20 seeds)",
            "drop_smallest": "drop smallest", "exhaustive_j": r"exhaustive ($J$)"}
PLAIN = {"delta_greedy": "delta_greedy", "kl_greedy": "kl_greedy", "random": "random",
         "drop_smallest": "drop_smallest", "exhaustive_kl": "exhaustive-KL", "exhaustive_j": "exhaustive-J"}
COLOR = {"delta_greedy": "#0072B2", "kl_greedy": "#009E73", "random": "#999999",
         "drop_smallest": "#D55E00", "exhaustive_j": "#CC79A7", "exhaustive_kl": "#000000"}
SEED_BOOT = 20261129
N_BOOT = 2000


# ------------------------------------------------------------------ loading
def load(root, kind):
    d = os.path.join(root, kind)
    need = ["results.csv", "determinism.csv", "pairs.csv", "instances.csv"]
    if not all(os.path.exists(os.path.join(d, f)) for f in need):
        return None
    out = {n[:-4]: pd.read_csv(os.path.join(d, n)) for n in need}
    out["dir"] = d
    return out


def per_instance(res):
    """One row per (inst, m, rule); random aggregated over its seeds."""
    key = ["inst", "m"]
    opt = res[res.rule == "exhaustive_kl"].set_index(key)["kl"].rename("kl_opt")
    jopt = res[res.rule == "exhaustive_j"].set_index(key)["j"].rename("j_opt")
    df = res.join(opt, on=key).join(jopt, on=key)
    df["ratio"] = np.where(df.kl_opt > 1e-12, df.kl / df.kl_opt, np.nan)
    df["jratio"] = df.j / df.j_opt
    df["reach"] = ((df.kl - df.kl_opt) <= df.dkl_se_vs_opt + 1e-12).astype(float)
    df["same_partition_as_opt"] = np.nan
    optp = res[res.rule == "exhaustive_kl"].set_index(key)["partition"].rename("opt_partition")
    df = df.join(optp, on=key)
    df["same_partition_as_opt"] = (df.partition == df.opt_partition).astype(float)
    df["max_moment_err"] = df[["mean_err", "second_err"]].max(axis=1)
    g = df.groupby(key + ["rule"], sort=False)
    agg = g.agg(kl=("kl", "mean"), kl_sd=("kl", "std"), kl_opt=("kl_opt", "first"), ratio=("ratio", "mean"),
                jratio=("jratio", "mean"), reach=("reach", "mean"),
                same_part=("same_partition_as_opt", "mean"), nll=("nll", "mean"),
                nll_p=("nll_p", "first"), moment=("max_moment_err", "max"),
                runtime_s=("runtime_s", "mean"), minority=("minority_ratio", "mean"),
                kl_e2=("kl_e2", "mean"), R=("R", "first"), d=("d", "first"),
                regime=("regime", "first"), kind=("kind", "first")).reset_index()
    agg["kl_sd"] = agg.kl_sd.fillna(0.0)
    # random's percentile rank for delta_greedy: share of random seeds strictly better (lower KL)
    rnd = df[df.rule == "random"][key + ["kl"]].rename(columns={"kl": "kl_rand"})
    dg = df[df.rule == "delta_greedy"][key + ["kl"]].rename(columns={"kl": "kl_delta"})
    pr = rnd.merge(dg, on=key)
    pr["better"] = (pr.kl_rand < pr.kl_delta - 1e-12).astype(float)
    pr["tie"] = ((pr.kl_rand - pr.kl_delta).abs() <= 1e-12).astype(float)
    rank = pr.groupby(key).agg(rand_better=("better", "mean"), rand_tie=("tie", "mean")).reset_index()
    return agg, rank


def det_text(det, mmin):
    d = det[det.m >= mmin] if len(det) else det
    out = {}
    for rule in ["delta_greedy", "kl_greedy", "drop_smallest", "exhaustive_j", "exhaustive_kl", "random_fixed_seed"]:
        s = d[d.rule == rule]
        out[rule] = (s.n_identical == s.n_perm).all() if len(s) else None
    s = d[d.rule == "random_across_seeds"]
    out["random_seed_dependent_frac"] = float((s.n_distinct > 1).mean()) if len(s) else None
    return out


def boot_ci(agg_rule, col, fn, rng):
    """Cluster bootstrap over mixtures (an inst appears with all its m)."""
    groups = [g[col].to_numpy() for _, g in agg_rule.groupby("inst")]
    n = len(groups)
    if n == 0:
        return (np.nan, np.nan)
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        vals.append(fn(np.concatenate([groups[i] for i in idx])))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


# ------------------------------------------------------------------ Table A
def block_stats(agg, det, mmin, with_nll):
    a = agg[agg.m >= mmin]
    rng = np.random.default_rng(SEED_BOOT)
    dt = det_text(det, mmin)
    rows = {}
    for rule in RULES:
        s = a[a.rule == rule]
        if s.empty:
            continue
        r = {"n_instances": int(len(s)),
             "mean_kl": float(s.kl.mean()),
             "kl_sd_within": float(s.kl_sd.mean()) if rule == "random" else float("nan"),
             "median_ratio": float(np.nanmedian(s.ratio)),
             "mean_ratio": float(np.nanmean(s.ratio)),
             "pct_opt": float(100 * s.reach.mean()),
             "pct_same_partition": float(100 * s.same_part.mean()),
             "mean_jratio": float(s.jratio.mean()) if s.jratio.notna().any() else float("nan"),
             "nll": float(s.nll.mean()) if with_nll and s.nll.notna().any() else float("nan"),
             "n_nll": int(s.nll.notna().sum()) if with_nll else 0,
             "max_moment_err": float(s.moment.max()),
             "runtime_ms": float(1000 * s.runtime_s.mean()),
             "median_minority_ratio": float(np.nanmedian(s.minority))}
        if rule in ("delta_greedy", "kl_greedy"):
            r["pct_opt_ci"] = boot_ci(s, "reach", lambda v: 100 * np.nanmean(v), rng)
            r["median_ratio_ci"] = boot_ci(s, "ratio", lambda v: np.nanmedian(v), rng)
            r["mean_ratio_ci"] = boot_ci(s, "ratio", lambda v: np.nanmean(v), rng)
        if rule in dt:
            r["deterministic"] = bool(dt[rule])
        rows[rule] = r
    if "random" in rows:
        rows["random"]["deterministic"] = False if (dt["random_seed_dependent_frac"] or 0) > 0 else True
        rows["random"]["seed_dependent_frac"] = dt["random_seed_dependent_frac"]
        rows["random"]["deterministic_fixed_seed"] = dt["random_fixed_seed"]
    if with_nll and len(a):
        rows["_original_p"] = {"nll": float(a[a.rule == "exhaustive_kl"].nll_p.mean())}
    return rows


def _det_cell(rule, r):
    if "deterministic" not in r:
        return "--"
    if rule == "random":
        return "no (seed)"
    return "yes" if r["deterministic"] else "no"


def fmt(x, f):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, f)


def table_a(blocks, tex_path, csv_path):
    recs = []
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"Rule & mean KL & median $\frac{\mathrm{KL}}{\mathrm{KL}_{opt}}$ & \% at KL opt. & "
             r"mean $\frac{J}{J_{opt}}$ & NLL/$d$ & max moment err. & ms/call & determ. \\", r"\midrule"]
    for bi, (title, stats, with_nll) in enumerate(blocks):
        if bi:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{9}{l}{\emph{%s}} \\" % title)
        for rule in RULES:
            r = stats.get(rule)
            if r is None:
                lines.append(r"%s & \multicolumn{8}{c}{missing} \\" % LABEL[rule])
                continue
            kl = fmt(r["mean_kl"], ".3f")
            if rule == "random":
                kl += r" $\pm$ " + fmt(r["kl_sd_within"], ".3f")
            lines.append(" & ".join([LABEL[rule], kl, fmt(r["median_ratio"], ".3f"), fmt(r["pct_opt"], ".1f"),
                                     fmt(r["mean_jratio"], ".3f"), fmt(r["nll"], ".3f") if with_nll else "--",
                                     fmt(r["max_moment_err"], ".1e"), fmt(r["runtime_ms"], ".2f"),
                                     _det_cell(rule, r)]) + r" \\")
            recs.append({"block": title, "rule": PLAIN[rule],
                         **{k: v for k, v in r.items() if not isinstance(v, tuple)},
                         **{k + "_lo": v[0] for k, v in r.items() if isinstance(v, tuple)},
                         **{k + "_hi": v[1] for k, v in r.items() if isinstance(v, tuple)}})
        if with_nll and "_original_p" in stats:
            lines.append(r"original $p$ ($R$ comps.) & 0 & 1 & -- & -- & %s & -- & -- & -- \\"
                         % fmt(stats["_original_p"]["nll"], ".3f"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(tex_path, "w").write("\n".join(lines) + "\n")
    pd.DataFrame(recs).to_csv(csv_path, index=False)


# ------------------------------------------------------------------ Spearman
def spearman_table(pairs_by_kind):
    recs = []
    for name, pr in pairs_by_kind.items():
        for scope, sub in (("first merge (R->R-1)", pr[pr.step == 0]), ("every step on the greedy path", pr)):
            rho_d, rho_b, top_d, top_b, chance, regret_d, regret_b = [], [], [], [], [], [], []
            for _, g in sub.groupby(["inst", "step"]):
                if len(g) < 3 or g.kl_inc.nunique() < 2:
                    continue
                if g.delta.nunique() >= 2:
                    rho_d.append(spearmanr(g.delta, g.kl_inc)[0])
                if g.runnalls_B.nunique() >= 2:
                    rho_b.append(spearmanr(g.runnalls_B, g.kl_inc)[0])
                best = g.kl_inc.min()
                top_d.append(float(g.kl_inc.iloc[int(np.argmin(g.delta.to_numpy()))] <= best + 1e-12))
                top_b.append(float(g.kl_inc.iloc[int(np.argmin(g.runnalls_B.to_numpy()))] <= best + 1e-12))
                chance.append(1.0 / len(g))
                regret_d.append(g.kl_inc.iloc[int(np.argmin(g.delta.to_numpy()))] - best)
                regret_b.append(g.kl_inc.iloc[int(np.argmin(g.runnalls_B.to_numpy()))] - best)
            if not rho_d:
                continue
            rho_d, rho_b = np.array(rho_d), np.array(rho_b)
            recs.append({"data": name, "scope": scope, "n_decisions": len(rho_d),
                         "rho_delta_median": np.median(rho_d), "rho_delta_mean": rho_d.mean(),
                         "rho_delta_q25": np.percentile(rho_d, 25), "rho_delta_q75": np.percentile(rho_d, 75),
                         "rho_delta_frac_lt_0.5": float((rho_d < 0.5).mean()),
                         "rho_B_median": np.median(rho_b) if len(rho_b) else np.nan,
                         "top1_delta": float(np.mean(top_d)), "top1_B": float(np.mean(top_b)),
                         "top1_chance": float(np.mean(chance)),
                         "mean_regret_delta": float(np.mean(regret_d)), "mean_regret_B": float(np.mean(regret_b)),
                         "pooled_rho_delta": spearmanr(sub.delta, sub.kl_inc)[0]})
    return pd.DataFrame(recs)


def spearman_tex(df, path):
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Data & Candidate merges & decisions & median $\rho(\Delta, \Delta\mathrm{KL})$ & IQR & "
             r"median $\rho(B, \Delta\mathrm{KL})$ & top-1 $\Delta$ / $B$ / chance \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join([r["data"], r["scope"], str(int(r.n_decisions)), fmt(r.rho_delta_median, ".2f"),
                                 "[%s, %s]" % (fmt(r.rho_delta_q25, ".2f"), fmt(r.rho_delta_q75, ".2f")),
                                 fmt(r.rho_B_median, ".2f"),
                                 "%s / %s / %s" % (fmt(r.top1_delta, ".2f"), fmt(r.top1_B, ".2f"), fmt(r.top1_chance, ".2f"))])
                     + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ figures
def fig_b(aggs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for ax, (title, agg) in zip(axes, aggs):
        ax.set_title(title, loc="left", fontsize=10)
        if agg is None:
            ax.text(0.5, 0.5, "missing (run not available)", ha="center", va="center", transform=ax.transAxes)
            continue
        a = agg[(agg.m >= 2) & agg.ratio.notna()]
        n = len(a[a.rule == "delta_greedy"])
        for rule in ("exhaustive_j", "delta_greedy", "kl_greedy", "random", "drop_smallest"):
            v = np.sort(a[a.rule == rule].ratio.to_numpy())
            if not len(v):
                continue
            y = np.arange(1, len(v) + 1) / len(v)
            ax.step(np.maximum(v, 1.0), y, where="post", color=COLOR[rule], lw=1.8 if rule == "delta_greedy" else 1.4,
                    label=FIGLABEL[rule])
        ax.set_xscale("log")
        ax.set_xlim(1.0, 1e3)  # display cap; the table reports the full tails
        ax.set_xlabel(r"$\mathrm{KL}(\mathrm{rule}) / \mathrm{KL}(\mathrm{optimum})$", fontsize=9)
        ax.set_ylabel("fraction of instances")
        ax.set_ylim(0, 1.01)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_c(syn, real, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    cols = [("separated", syn), ("overlapping", syn), ("imbalanced", syn), ("real", real)]
    rows = [("delta_greedy", "ratio", r"$\Delta$-greedy: mean KL/KL$_{opt}$"),
            ("delta_greedy", "reach", r"$\Delta$-greedy: % at KL optimum"),
            ("kl_greedy", "ratio", r"$\kappa$-greedy: mean KL/KL$_{opt}$")]
    Rs, Ms = list(range(3, 11)), list(range(1, 10))
    MIN_N = 10
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.6), constrained_layout=True)
    ims = {}
    for i, (rule, col, rtitle) in enumerate(rows):
        for j, (reg, agg) in enumerate(cols):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(reg, fontsize=10, loc="left")
            if agg is None:
                ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            s_ = agg[(agg.rule == rule)]
            s_ = s_[s_.regime == reg] if reg != "real" else s_
            V = np.full((len(Rs), len(Ms)), np.nan)
            N = np.zeros((len(Rs), len(Ms)), dtype=int)
            for ri, R in enumerate(Rs):
                for mi, m in enumerate(Ms):
                    c = s_[(s_.R == R) & (s_.m == m)]
                    N[ri, mi] = len(c)
                    if len(c) >= MIN_N:
                        V[ri, mi] = 100 * c.reach.mean() if col == "reach" else np.nanmean(c.ratio)
            cmap = matplotlib.colormaps["magma_r" if col == "ratio" else "viridis"].copy()
            cmap.set_bad("#d9d9d9")  # n < MIN_N or no instances: grey
            norm = LogNorm(vmin=1.0, vmax=3.0) if col == "ratio" else matplotlib.colors.Normalize(0, 100)
            im = ax.imshow(np.ma.masked_invalid(V), origin="lower", aspect="auto", cmap=cmap, norm=norm)
            ims[(i, j)] = im
            for ri in range(len(Rs)):
                for mi in range(len(Ms)):
                    if N[ri, mi] > 0:
                        v = V[ri, mi]
                        txt = ("n=%d" % N[ri, mi]) if not np.isfinite(v) else (
                            ("%.0f" % v if col == "reach" else "%.2f" % v) + "\nn=%d" % N[ri, mi])
                        dark = np.isfinite(v) and ((col == "reach" and v < 55) or (col == "ratio" and v > 1.9))
                        ax.text(mi, ri, txt, ha="center", va="center", fontsize=5.5, color="white" if dark else "#222")
            ax.set_xticks(range(len(Ms)), [str(m) for m in Ms], fontsize=7)
            ax.set_yticks(range(len(Rs)), [str(R) for R in Rs], fontsize=7)
            if j == 0:
                ax.set_ylabel(rtitle + "\n$R$ (components)", fontsize=8)
            if i == 2:
                ax.set_xlabel("$m$ (target components)", fontsize=8)
        # one colour bar per row, attached to the last non-missing panel of the row
        last = max([j for j in range(4) if (i, j) in ims], default=None)
        if last is not None:
            cb = fig.colorbar(ims[(i, last)], ax=axes[i, :].tolist(), shrink=0.9, pad=0.01)
            cb.ax.tick_params(labelsize=7)
            cb.set_label("%" if rows[i][1] == "reach" else "ratio (capped at 3)", fontsize=7)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ failure cases
def failure_cases(kind_name, agg, rank, res, pairs, mixtures, k=3, by="ratio"):
    from misfp import ClassMixture
    from misfp.merge import merge_to_cap_traced
    import torch
    a = agg[(agg.m >= 2) & (agg.rule == "delta_greedy") & agg.ratio.notna()].copy()
    a["gap"] = a.kl - a.kl_opt
    a = a.sort_values(by, ascending=False)
    out = []
    parts = res[res.rule.isin(["delta_greedy", "exhaustive_kl", "kl_greedy"])]
    for _, r in a.head(k).iterrows():
        inst, m = r.inst, int(r.m)
        mx = mixtures[inst]
        p = ClassMixture(0, mx["counts"], mx["means"], mx["variances"]).canonical()
        w = (p.weights).tolist()
        pd_ = parts[(parts.inst == inst) & (parts.m == m)].set_index("rule")["partition"]
        gd = [set(map(int, g.split(","))) for g in pd_["delta_greedy"].split("|")]
        go = [set(map(int, g.split(","))) for g in pd_["exhaustive_kl"].split("|")]
        row = {"inst": inst, "m": m, "R": int(r.R), "d": int(r.d), "regime": r.regime,
               "kl_delta": float(r.kl), "kl_opt": float(r.kl_opt), "ratio": float(r.ratio),
               "partition_delta": pd_["delta_greedy"], "partition_opt": pd_["exhaustive_kl"],
               "kl_greedy_ratio": float(agg[(agg.inst == inst) & (agg.m == m) & (agg.rule == "kl_greedy")].ratio.iloc[0]),
               "weights": [round(x, 4) for x in w]}
        # first greedy merge that joins two components the optimum keeps apart
        step_div = None
        for step in range(0, p.R - m):
            _, groups, _ = merge_to_cap_traced(p, p.R - step - 1, "delta_greedy")
            gs = [set(g) for g in groups]
            new = [g for g in gs if len(g) > 1]
            if any(not any(g <= o for o in go) for g in new):
                step_div = step
                break
        row["first_divergent_step"] = step_div
        if step_div is not None:
            sp = pairs[(pairs.inst == inst) & (pairs.step == step_div)]
            ch = sp.loc[sp.delta.idxmin()]
            best = sp.loc[sp.kl_inc.idxmin()]
            rank_d = int((sp.delta < ch.delta).sum()) + 1
            rank_of_best = int((sp.delta < best.delta).sum()) + 1
            _, g_before, _ = merge_to_cap_traced(p, p.R - step_div, "delta_greedy")
            ga, gb = g_before[int(ch.a)], g_before[int(ch.b)]
            wa, wb = sum(w[i] for i in ga), sum(w[i] for i in gb)
            row.update(divergent={"merged_groups": [sorted(ga), sorted(gb)], "merged_weights": [round(wa, 4), round(wb, 4)],
                                  "delta_chosen_delta": float(ch.delta), "delta_chosen_kl_inc": float(ch.kl_inc),
                                  "klcheapest_pair": [sorted(g_before[int(best.a)]), sorted(g_before[int(best.b)])],
                                  "klcheapest_kl_inc": float(best.kl_inc), "klcheapest_delta_rank": rank_of_best,
                                  "n_candidates": int(len(sp)), "smallest_component_weight": round(min(w), 4),
                                  "smallest_component_index": int(np.argmin(w)),
                                  "minority_involved": bool(int(np.argmin(w)) in (set(ga) | set(gb)))})
        out.append(row)
    return out


def fc_text(kind_name, cases):
    L = ["### %s" % kind_name, ""]
    for c in cases:
        L.append("**%s** (d=%d, R=%d, m=%d, regime=%s): KL(delta_greedy)=%.4f vs optimum %.4f, ratio %.2f; kl_greedy ratio %.2f. "
                 "Component weights %s. delta_greedy partition `%s`; optimum partition `%s`."
                 % (c["inst"], c["d"], c["R"], c["m"], c["regime"], c["kl_delta"], c["kl_opt"], c["ratio"],
                    c["kl_greedy_ratio"], c["weights"], c["partition_delta"], c["partition_opt"]))
        dv = c.get("divergent")
        if dv:
            L.append("  First departure from the optimum at greedy step %d: delta_greedy merged groups %s and %s "
                     "(weights %s; Delta=%.3g, true KL increase %.4f) because that pair had the smallest Delta; the pair that "
                     "increases KL least at that step was %s (KL increase %.4f, Delta rank %d of %d). "
                     "The smallest component (index %d, weight %.4f) %s in the merge delta_greedy chose."
                     % (c["first_divergent_step"], dv["merged_groups"][0], dv["merged_groups"][1], dv["merged_weights"],
                        dv["delta_chosen_delta"], dv["delta_chosen_kl_inc"], dv["klcheapest_pair"], dv["klcheapest_kl_inc"],
                        dv["klcheapest_delta_rank"], dv["n_candidates"], dv["smallest_component_index"],
                        dv["smallest_component_weight"], "was involved" if dv["minority_involved"] else "was not involved"))
        L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------ main
def md_table(stats_by_block):
    out = []
    for title, stats, with_nll in stats_by_block:
        out += ["**%s**" % title, "", "| rule | mean KL | median KL/KL_opt | % at KL opt. | mean J/J_opt | NLL/d | max moment err. | ms/call | deterministic |",
                "|---|---|---|---|---|---|---|---|---|"]
        for rule in RULES:
            r = stats.get(rule)
            if r is None:
                out.append("| %s | missing |||||||| |" % PLAIN[rule])
                continue
            kl = fmt(r["mean_kl"], ".3f") + (" ± " + fmt(r["kl_sd_within"], ".3f") if rule == "random" else "")
            out.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                PLAIN[rule], kl, fmt(r["median_ratio"], ".3f"), fmt(r["pct_opt"], ".1f"), fmt(r["mean_jratio"], ".3f"),
                fmt(r["nll"], ".3f") if with_nll else "--", fmt(r["max_moment_err"], ".1e"), fmt(r["runtime_ms"], ".2f"),
                _det_cell(rule, r).replace("no (seed)", "no (seed-dependent)")))
        if with_nll and "_original_p" in stats:
            out.append("| original p (R comps) | 0 | 1 | -- | -- | %s | -- | -- | -- |" % fmt(stats["_original_p"]["nll"], ".3f"))
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = a.root
    import torch
    data = {k: load(root, k) for k in ("synthetic", "real")}
    numbers, blocks, aggs, ranks, mixes = {"missing": [k for k, v in data.items() if v is None]}, [], {}, {}, {}
    for kind, title in (("synthetic", "Synthetic"), ("real", "Real (MiSFP-K4, CIFAR-100, Dir(0.1))")):
        d = data[kind]
        if d is None:
            continue
        res = d["results"]
        if kind == "real":
            ok = set(d["instances"][d["instances"].status == "ok"].inst)
            res = res[res.inst.isin(ok)]
        agg, rank = per_instance(res)
        aggs[kind], ranks[kind] = agg, rank
        mixes[kind] = torch.load(os.path.join(d["dir"], "mixtures.pt"), weights_only=False)
        for mmin, suffix in ((1, "all m"), (2, "m >= 2")):
            st = block_stats(agg, d["determinism"], mmin, with_nll=(kind == "real"))
            blocks.append(("%s, %s (%d instances)" % (title, suffix, st["delta_greedy"]["n_instances"] if "delta_greedy" in st else 0),
                           st, kind == "real"))
            numbers["%s_%s" % (kind, "m>=%d" % mmin)] = {k: v for k, v in st.items()}
        numbers["%s_n_mixtures" % kind] = int(agg.inst.nunique())
        oo = res[(res.rule == "exhaustive_kl") & (res.m >= 2)]
        numbers["%s_ratio_excluded" % kind] = {
            "n_m_ge_2": int(len(oo)), "n_excluded_kl_opt_le_1e-12": int((oo.kl <= 1e-12).sum()),
            "n_plotted_figB": int((oo.kl > 1e-12).sum()), "max_abs_kl_opt_of_excluded": float(oo[oo.kl <= 1e-12].kl.abs().max()) if (oo.kl <= 1e-12).any() else 0.0,
            "n_excluded_negative_kl_opt": int((oo.kl < 0).sum())}
        numbers["%s_n_instances_m>=1" % kind] = int(len(agg[agg.rule == "delta_greedy"]))
        # percentile rank of delta within the random distribution (m>=2)
        rk = rank.merge(agg[agg.rule == "delta_greedy"][["inst", "m"]], on=["inst", "m"])
        rk = rk[rk.m >= 2]
        numbers["%s_delta_rank_in_random" % kind] = {
            "mean_pct_random_strictly_better": float(100 * rk.rand_better.mean()),
            "median_pct_random_strictly_better": float(100 * rk.rand_better.median()),
            "mean_pct_random_tied": float(100 * rk.rand_tie.mean())}
        # selection-bias check: KL of the exhaustive-KL partition on the independent sample set
        e = agg[(agg.m >= 2) & (agg.rule == "exhaustive_kl")]
        dd = agg[(agg.m >= 2) & (agg.rule == "delta_greedy")]
        numbers["%s_selection_bias_check" % kind] = {
            "mean_kl_opt_on_E1": float(e.kl.mean()), "mean_kl_opt_on_independent_E2": float(e.kl_e2.mean()),
            "mean_kl_delta_on_E1": float(dd.kl.mean()), "mean_kl_delta_on_independent_E2": float(dd.kl_e2.mean()),
            "pct_delta_E2_ratio_gt_1.0": float(100 * (dd.set_index(["inst", "m"]).kl_e2 > e.set_index(["inst", "m"]).kl_e2 + 1e-12).mean())}
        tv = res[res.rule == "exhaustive_kl"].table_vs_direct
        numbers["%s_table_vs_direct_max_absdiff" % kind] = float(tv.max())
        if kind == "real":
            inst = d["instances"]
            numbers["real_instances"] = {"jobs": int(len(inst)), "used": int((inst.status == "ok").sum()),
                                         "skipped": inst.status.value_counts().to_dict(),
                                         "by_round": inst[inst.status == "ok"].groupby("round").size().to_dict(),
                                         "R_dist": inst[inst.status == "ok"].R.value_counts().sort_index().to_dict(),
                                         "n_with_nll": int(res[res.rule == "delta_greedy"].nll.notna().sum())}
    os.makedirs(root, exist_ok=True)
    if blocks:
        table_a(blocks, os.path.join(root, "table_A_all.tex"), os.path.join(root, "table_A.csv"))      # every block
        table_a([b for b in blocks if "m >= 2" in b[0]], os.path.join(root, "table_A.tex"), os.path.join(root, "_tmp_A_main.csv"))
        table_a([b for b in blocks if "all m" in b[0]], os.path.join(root, "table_A_allm.tex"), os.path.join(root, "_tmp_A_allm.csv"))
        for tmp in ("_tmp_A_main.csv", "_tmp_A_allm.csv"):
            os.remove(os.path.join(root, tmp))
    pk = {k: data[k]["pairs"] for k in ("synthetic", "real") if data[k] is not None}
    if pk:
        sp = spearman_table(pk)
        sp.to_csv(os.path.join(root, "table_spearman.csv"), index=False)
        spearman_tex(sp, os.path.join(root, "table_spearman.tex"))
        numbers["spearman"] = sp.to_dict(orient="records")
    fig_b([("Synthetic", aggs.get("synthetic")), ("Real", aggs.get("real"))], os.path.join(root, "figB_cdf.pdf"))
    fig_c(aggs.get("synthetic"), aggs.get("real"), os.path.join(root, "figC_ratio.pdf"))
    fc_md = ["# Failure cases: the three worst delta_greedy instances (largest KL/KL_opt, m >= 2)", "",
             "Generated by make_tables.py from results.csv / pairs.csv / mixtures.pt.", ""]
    numbers["failure_cases"] = {}
    for kind, name in (("synthetic", "Synthetic"), ("real", "Real")):
        if kind in aggs:
            cases = failure_cases(name, aggs[kind], ranks[kind], data[kind]["results"], data[kind]["pairs"], mixes[kind])
            numbers["failure_cases"][kind] = cases
            fc_md.append(fc_text(name + " -- worst by ratio KL/KL_opt (can be dominated by near-zero KL_opt)", cases))
            cases2 = failure_cases(name, aggs[kind], ranks[kind], data[kind]["results"], data[kind]["pairs"], mixes[kind], by="gap")
            numbers["failure_cases"][kind + "_by_abs_gap"] = cases2
            fc_md.append(fc_text(name + " -- worst by absolute excess KL (KL - KL_opt, nats)", cases2))
        else:
            fc_md.append("### %s\n\nmissing (no results)\n" % name)
    open(os.path.join(root, "failure_cases.md"), "w").write("\n".join(fc_md))
    json.dump(numbers, open(os.path.join(root, "offline_numbers.json"), "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    # summary (the five sentences are a template filled from offline_numbers.json)
    import summary_text
    open(os.path.join(root, "OFFLINE_SUMMARY.md"), "w").write(
        summary_text.render(numbers, md_table(blocks), pd.read_csv(os.path.join(root, "table_spearman.csv")) if pk else None,
                            "\n".join(fc_md)))
    print("wrote tables/figures to", root)


if __name__ == "__main__":
    main()
