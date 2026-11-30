#!/usr/bin/env python3
"""Collect the end-to-end merge-rule runs (Part C/D).

    e2e_collect.py --root results/misfp/merge_ablation

Reads, for every queued run (build_queue_e2e.py): <root>/e2e/.markers/<eid>.done, the run's
misfp_summary.json / misfp_rounds.jsonl under <root>/e2e/outputs/<eid>/ and its provenance JSON.
Writes <root>/e2e/runs.csv, <root>/e2e/e2e_summary.json, <root>/table_e2e.tex.

Metric: final-round TEST top-1 and macro-F1 (percent), as in the journal_v1 campaign; nothing is
selected on test data. A run without a .done marker (failed, running, not started) is MISSING: it is
listed, never imputed, and never enters a paired comparison. A paired difference needs the same seed
completed under both rules.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import merge_events as me  # noqa: E402
import build_queue_e2e as bq  # noqa: E402

RULE_LABEL = {"kl_greedy": r"$\kappa$-greedy (MiSFP)", "delta_greedy": r"$\Delta$-greedy",
              "random": "random", "drop_smallest": "drop smallest"}
SETTING_LABEL = {"S1": "S1: default caps", "S2": "S2: client budget 2.0", "S3": "S3: edge-out cap 2"}
ORDER = ["kl_greedy", "delta_greedy", "random", "drop_smallest"]


def parse_eid(eid):
    _, st, rest = eid.split("_", 2)          # e2e_S2_kl_greedy_s1
    rule, seed = rest.rsplit("_s", 1)
    return st, rule, int(seed)


def collect(root):
    e2e = os.path.join(root, "e2e")
    rows = []
    for tier, eid, _ in bq.runs():
        st, rule, seed = parse_eid(eid)
        r = {"eid": eid, "tier": tier, "setting": st, "rule": rule, "seed": seed, "status": "missing"}
        done = os.path.exists(os.path.join(e2e, ".markers", eid + ".done"))
        failed = os.path.exists(os.path.join(e2e, ".markers", eid + ".failed"))
        sums = glob.glob(os.path.join(e2e, "outputs", eid, "**", "misfp_summary.json"), recursive=True)
        if done and len(sums) == 1:
            s = json.load(open(sums[0]))
            fr = s["test_final_round"]
            ep = int(s["epochs"])
            pb = s["prototype_payload_bytes"]
            cm = s["communication_MB"]
            r.update(status="ok", epochs=ep, acc=100 * fr["accuracy"], macro_f1=100 * fr["macro_f1"],
                     total_MB=cm["total_comm_MB"], MB_per_round=cm["total_comm_MB"] / ep,
                     proto_MB=(pb["client_to_edge"] + pb["edge_to_cloud"]) / 2 ** 20,
                     proto_CE_MB=pb["client_to_edge"] / 2 ** 20, proto_EC_MB=pb["edge_to_cloud"] / 2 ** 20,
                     wall_h=s["wall_time_s"] / 3600.0, config_hash=s["resolved_config_hash"])
            ev = me.run_summary(os.path.dirname(sums[0]))
            tot_m = 0.0
            for site in ("client", "edge_in", "edge_out", "cloud"):
                d = ev.get(site, {})
                r["merges_per_round_" + site] = d.get("merges_per_round", np.nan)
                r["merge_cost_" + site] = d.get("merge_cost_total", np.nan)
                r["comps_per_class_before_" + site] = d.get("comps_per_class_before", np.nan)
                r["comps_per_class_after_" + site] = d.get("comps_per_class_after", np.nan)
                tot_m += d.get("merges_per_round", 0.0)
            r["merges_per_round"] = tot_m
        elif failed:
            r["status"] = "failed"
        rows.append(r)
    df = pd.DataFrame(rows)
    for c in ("acc", "macro_f1", "total_MB", "MB_per_round", "proto_MB", "proto_CE_MB", "proto_EC_MB", "wall_h", "merges_per_round"):
        if c not in df:
            df[c] = np.nan
    df.to_csv(os.path.join(e2e, "runs.csv"), index=False)
    return df


def paired(df, st, rule, col="acc"):
    """rule - kl_greedy, same seed, both completed. Returns dict or None."""
    a = df[(df.setting == st) & (df.rule == rule) & (df.status == "ok")].set_index("seed")[col]
    b = df[(df.setting == st) & (df.rule == "kl_greedy") & (df.status == "ok")].set_index("seed")[col]
    seeds = sorted(set(a.index) & set(b.index))
    if not seeds:
        return None
    d = (a.loc[seeds] - b.loc[seeds]).to_numpy()
    n = len(d)
    out = {"n": n, "seeds": seeds, "mean": float(d.mean()), "sd": float(d.std(ddof=1)) if n > 1 else float("nan")}
    if n > 1:
        h = stats.t.ppf(0.975, n - 1) * out["sd"] / np.sqrt(n)
        out.update(ci_lo=float(d.mean() - h), ci_hi=float(d.mean() + h), excludes_zero=bool(d.mean() - h > 0 or d.mean() + h < 0))
    return out


def ms(x, fmt=".2f"):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return "--"
    return format(x.mean(), fmt) + (r" $\pm$ " + format(x.std(ddof=1), fmt) if len(x) > 1 else "")


def summarize(df):
    out = {"n_runs_queued": int(len(df)), "n_ok": int((df.status == "ok").sum()),
           "missing": df[df.status != "ok"].eid.tolist(), "cells": {}, "paired": {}}
    for (st, rule), g in df.groupby(["setting", "rule"]):
        ok = g[g.status == "ok"]
        out["cells"]["%s|%s" % (st, rule)] = {
            "n": int(len(ok)), "seeds": sorted(ok.seed.tolist()),
            "acc_mean": float(ok.acc.mean()) if len(ok) else None, "acc_sd": float(ok.acc.std(ddof=1)) if len(ok) > 1 else None,
            "f1_mean": float(ok.macro_f1.mean()) if len(ok) else None,
            "total_MB": float(ok.total_MB.mean()) if len(ok) else None, "proto_MB": float(ok.proto_MB.mean()) if len(ok) else None,
            "merges_per_round": float(ok.merges_per_round.mean()) if len(ok) else None,
            "wall_h": float(ok.wall_h.mean()) if len(ok) else None}
    for st in ("S1", "S2", "S3"):
        for rule in ("delta_greedy", "random", "drop_smallest"):
            pr = paired(df, st, rule)
            if pr:
                pr["f1"] = paired(df, st, rule, "macro_f1")
                out["paired"]["%s|%s" % (st, rule)] = pr
    ks = [v for k, v in out["paired"].items() if k.endswith("|delta_greedy") and "ci_lo" in v]
    out["n_settings_kappa_vs_delta_with_ci"] = len(ks)
    out["n_settings_kappa_vs_delta_ci_excludes_zero"] = int(sum(v["excludes_zero"] for v in ks))
    return out


def table_tex(df, path):
    L = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
         r"Setting & Rule & Acc.\ (\%) & Macro-F1 (\%) & Acc.\ diff.\ (rule $-$ $\kappa$-greedy), mean $\pm$ SD [95\% CI] ($n$) & Total MB & Proto.\ MB & Merges/round & Wall h \\",
         r"\midrule"]
    first = True
    for st in ("S1", "S2", "S3"):
        sub = df[df.setting == st]
        if sub.empty:
            continue
        if not first:
            L.append(r"\midrule")
        first = False
        for rule in ORDER:
            g = sub[sub.rule == rule]
            if g.empty:
                continue
            ok = g[g.status == "ok"]
            nmiss = int((g.status != "ok").sum())
            if ok.empty:
                L.append(r"%s & %s & \multicolumn{7}{c}{missing (%d/%d runs not finished)} \\" % (
                    SETTING_LABEL[st] if rule == ORDER[0] else "", RULE_LABEL[rule], nmiss, len(g)))
                continue
            if rule == "kl_greedy":
                dcell = "--"
            else:
                pr = paired(df, st, rule)
                if pr is None:
                    dcell = "missing"
                elif pr["n"] < 2:
                    dcell = "%+.2f (n=1)" % pr["mean"]
                else:
                    dcell = "%+.2f $\\pm$ %.2f [%+.2f, %+.2f] (%d)" % (pr["mean"], pr["sd"], pr["ci_lo"], pr["ci_hi"], pr["n"])
            L.append(" & ".join([SETTING_LABEL[st] if rule == ORDER[0] else "", RULE_LABEL[rule] + (" ($n$=%d)" % len(ok) if nmiss else ""),
                                 ms(ok.acc), ms(ok.macro_f1), dcell, ms(ok.total_MB, ".0f"), ms(ok.proto_MB, ".1f"),
                                 ms(ok.merges_per_round, ".0f"), ms(ok.wall_h, ".1f")]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    df = collect(a.root)
    sm = summarize(df)
    json.dump(sm, open(os.path.join(a.root, "e2e", "e2e_summary.json"), "w"), indent=2, default=str)
    table_tex(df, os.path.join(a.root, "table_e2e.tex"))
    print("runs ok %d / %d" % (sm["n_ok"], sm["n_runs_queued"]))
