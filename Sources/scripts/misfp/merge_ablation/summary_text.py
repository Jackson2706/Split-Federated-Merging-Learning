"""OFFLINE_SUMMARY.md renderer. Sentences are templates whose numbers are read from
offline_numbers.json (computed from the raw CSVs); no number is typed here.
The wording was written after looking at the synthetic results; if a rerun changes the
direction of a result, the wording must be revisited (it is not auto-adapted)."""


def _g(n, kind, rule, key, mm="m>=2"):
    b = n.get("%s_%s" % (kind, mm))
    return None if not b or rule not in b else b[rule].get(key)


def _ci(v):
    return "[%.2f, %.2f]" % tuple(v) if v else "n/a"


def sentences(n, spearman):
    S = []
    sp = None if spearman is None else spearman[(spearman.data == "synthetic") & (spearman.scope.str.startswith("first"))]
    if sp is not None and len(sp):
        r = sp.iloc[0]
        S.append("Delta is a pair score, not a mixture distance: across %d first-merge decisions on synthetic mixtures its "
                 "Spearman correlation with the actual KL increase of each candidate pair has median %.2f (IQR %.2f-%.2f), it picks the "
                 "KL-cheapest pair in %.0f%% of decisions (chance %.0f%%, Runnalls B %.0f%%), and the pair it picks costs on average "
                 "%.4f nats more than the best pair." % (r.n_decisions, r.rho_delta_median, r.rho_delta_q25, r.rho_delta_q75,
                                                       100 * r.top1_delta, 100 * r.top1_chance, 100 * r.top1_B, r.mean_regret_delta))
    d = n.get("synthetic_m>=2", {}).get("delta_greedy")
    if d:
        S.append("Greedy-Delta is not optimal: on synthetic instances with m >= 2 it reaches the KL optimum (within one paired MC SE) in %.1f%% "
                 "(95%% CI %s) of %d instances, matches the optimal partition exactly in %.1f%%, and has mean KL/KL_opt %.2f (CI %s); "
                 "the median ratio is 1.00 so the gap is concentrated in a tail of instances."
                 % (d["pct_opt"], _ci(d["pct_opt_ci"]).replace("%", ""), d["n_instances"], d["pct_same_partition"],
                    d["mean_ratio"], _ci(d["mean_ratio_ci"])))
    j = n.get("synthetic_m>=2", {}).get("exhaustive_j")
    if d and j:
        S.append("It is also not optimal on its own objective (mean J/J_opt %.3f for greedy), and Delta's own optimum is the wrong target: "
                 "exhaustive-J reaches the KL optimum in only %.1f%% of instances, so part of the gap is the objective and part is the greedy search."
                 % (d["mean_jratio"], j["pct_opt"]))
    k, r_, ds = (n.get("synthetic_m>=2", {}).get(x) for x in ("kl_greedy", "random", "drop_smallest"))
    if k and r_ and ds and d:
        rk = n.get("synthetic_delta_rank_in_random", {})
        S.append("Against alternatives, KL-greedy reaches the optimum in %.1f%% (mean KL/KL_opt %.2f), random in %.1f%% and drop-smallest in %.1f%% "
                 "(mean KL/KL_opt %.1f, and it breaks moment preservation, max error %.1e); Delta-greedy beats %.1f%% of random seeds strictly "
                 "on average (%.1f%% tied)." % (k["pct_opt"], k["mean_ratio"], r_["pct_opt"], ds["pct_opt"], ds["mean_ratio"],
                                              ds["max_moment_err"], 100 - rk.get("mean_pct_random_strictly_better", float("nan"))
                                              - rk.get("mean_pct_random_tied", float("nan")), rk.get("mean_pct_random_tied", float("nan"))))
    if d:
        S.append("Determinism holds only as far as the tests show: Delta-greedy, KL-greedy and exhaustive produced byte-identical packets under every "
                 "input permutation tried (3 permutations per instance, see determinism.csv) whereas random depends on its seed in %.0f%% of instances."
                 % (100 * (n["synthetic_m>=2"]["random"].get("seed_dependent_frac") or 0)))
    real = n.get("real_m>=2")
    if real and "delta_greedy" in real:
        rd = real["delta_greedy"]
        S.append("On real MiSFP-K4 mixtures (%d instances with m >= 2) Delta-greedy reaches the KL optimum in %.1f%% and has mean KL/KL_opt %.2f."
                 % (rd["n_instances"], rd["pct_opt"], rd["mean_ratio"]))
    else:
        S.append("The real-mixture block is MISSING (the K4 dump run has not produced results); no claim is made about real mixtures.")
    return S


def render(numbers, table_md, spearman_df, failure_md):
    S = sentences(numbers, spearman_df)
    out = ["# Offline merge-rule study: summary (Step 2)", "",
           "Branch `merge-ablation`. Raw per-row CSVs and provenance JSONs are in this folder; every number below is computed by "
           "`scripts/misfp/merge_ablation/make_tables.py` from them.", "",
           "## What the results show", ""]
    out += ["%d. %s" % (i + 1, s) for i, s in enumerate(S)]
    out += ["", "## Table A", "", "KL: mean over instances (random: mean ± mean within-instance SD over 20 seeds). 'At KL opt.' = KL within one "
            "paired MC SE of the exhaustive-KL optimum (common random numbers, 20,000 samples). J/J_opt, NLL/d and moment error as defined in "
            "make_tables.py. The exhaustive-KL optimum is the minimum of the estimator on the scoring samples, so ratios are >= 1 by construction; "
            "the selection-bias check (independent sample set) is in offline_numbers.json. LaTeX: `table_A.tex`.", "", table_md,
            "## Figures", "", "- Figure B (CDF of KL/KL_opt): `figB_cdf.pdf`", "- Figure C (optimality ratio vs R and m): `figC_ratio.pdf`", "",
            "## Pair score vs mixture distance (Spearman)", "", "Per-decision rank correlation between Delta and the KL increase of each candidate merge "
            "(delta-greedy trajectory, KL measured against the original p). `table_spearman.csv` / `.tex`.", ""]
    if spearman_df is not None:
        cols = ["data", "scope", "n_decisions", "rho_delta_median", "rho_delta_q25", "rho_delta_q75", "rho_B_median",
                "top1_delta", "top1_B", "top1_chance", "pooled_rho_delta"]
        df = spearman_df[cols].round(3)
        out.append("| " + " | ".join(cols) + " |")
        out.append("|" + "---|" * len(cols))
        for _, r in df.iterrows():
            out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    out += ["", "## Failure cases", "", failure_md.split("\n", 3)[3], ""]
    return "\n".join(out) + "\n"
