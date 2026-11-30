#!/usr/bin/env python3
"""Part B: selection bias of the exhaustive optimum.

    selection_bias.py run       --root results/misfp/merge_ablation [--workers 16]
    selection_bias.py summarize --root results/misfp/merge_ablation

The exhaustive-KL partition was chosen by minimising the KL estimate on sample set E1, the same set
that scored every rule, so every ratio is >= 1 by construction. Here every rule's output (re-derived
deterministically; random with its original seeds) and the exhaustive partitions chosen on E1 are
re-scored on 3 INDEPENDENT sets of 20,000 draws from p (new seeds, same variance floor).

KL_opt^ind of an instance = KL of the E1-selected exhaustive-KL partition scored on the independent
set (an unbiased estimate of that partition's true KL; the true optimum can only be lower, so ratios
below 1 are possible). 'At optimum' = rule KL <= KL_opt^ind + one paired SE (common random numbers).
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

from misfp import ClassMixture, make_generator, mixture_log_prob, sample_mixture  # noqa: E402
from misfp.merge import class_var_floor, merge_to_cap_traced, pool_groups  # noqa: E402

N_IND = 20_000
N_SETS = 3
N_RANDOM_SEEDS = 20
RULES = ["delta_greedy", "kl_greedy", "random", "drop_smallest", "exhaustive_kl", "exhaustive_j"]


def _parse(part):
    return [list(map(int, g.split(","))) for g in part.split("|")]


def work(task):
    torch.set_num_threads(1)
    inst, arr, rows = task  # rows: results.csv rows of this instance (exhaustive partitions)
    p = ClassMixture(0, arr["counts"], arr["means"], arr["variances"]).canonical()
    fl = class_var_floor(p)
    sets = []
    for j in range(N_SETS):
        X, _ = sample_mixture(p, N_IND, make_generator("merge_ablation", "Eind", j, inst), fl)
        sets.append((X, mixture_log_prob(X, p, fl)))
    out = []
    for m in sorted({r["m"] for r in rows}):
        qs = {}
        part = {(r["rule"]): r["partition"] for r in rows if r["m"] == m and r["rule"].startswith("exhaustive")}
        qs[("exhaustive_kl", -1)] = pool_groups(p, _parse(part["exhaustive_kl"]))
        qs[("exhaustive_j", -1)] = pool_groups(p, _parse(part["exhaustive_j"]))
        for rule in ("delta_greedy", "kl_greedy", "drop_smallest"):
            qs[(rule, -1)] = merge_to_cap_traced(p, m, rule)[0]
        for s in range(N_RANDOM_SEEDS):
            qs[("random", s)] = merge_to_cap_traced(p, m, "random", make_generator("merge_ablation", "random", inst, m, s))[0]
        for j, (X, logp) in enumerate(sets):
            lq = {k: mixture_log_prob(X, q, fl) for k, q in qs.items()}
            opt = lq[("exhaustive_kl", -1)]
            for (rule, s), l in lq.items():
                d = logp - l
                out.append({"inst": inst, "m": m, "rule": rule, "seed": s, "set": j, "kl": float(d.mean()),
                            "dkl_se_vs_optpart": float((opt - l).std() / math.sqrt(N_IND)),
                            "kl_optpart": float((logp - opt).mean())})
    return out


def run(root, workers, limit=None):
    import torch as T
    t0 = time.time()
    tasks = []
    for kind in ("synthetic", "real"):
        d = os.path.join(root, kind)
        if not os.path.exists(os.path.join(d, "results.csv")):
            continue
        res = pd.read_csv(os.path.join(d, "results.csv"), usecols=["inst", "m", "rule", "partition"])
        res = res[res.rule.isin(["exhaustive_kl", "exhaustive_j"])]
        mix = T.load(os.path.join(d, "mixtures.pt"), weights_only=False)
        by = {k: g.to_dict("records") for k, g in res.groupby("inst")}
        for inst, arr in mix.items():
            if arr and inst in by:
                tasks.append((inst, {"counts": arr["counts"], "means": arr["means"], "variances": arr["variances"]}, by[inst]))
    if limit:
        tasks = tasks[::max(1, len(tasks) // limit)]
    allrows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        for i, r in enumerate(ex.map(work, tasks, chunksize=2)):
            allrows += r
            if (i + 1) % 100 == 0:
                print("%d/%d %.0fs" % (i + 1, len(tasks), time.time() - t0), flush=True)
    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(root, "selection_bias_rescore.csv.gz"), index=False)
    print("rows", len(df), "wall %.0fs" % (time.time() - t0))


# ------------------------------------------------------------------ summarize
def _rank(vals, higher_better=False):
    s = pd.Series(vals).sort_values(ascending=not higher_better, kind="stable")
    return list(s.index)


def summarize(root):
    rs = pd.read_csv(os.path.join(root, "selection_bias_rescore.csv.gz"))
    out = {"n_sets": N_SETS, "n_samples_per_set": N_IND}
    rows_tab = []
    for kind in ("synthetic", "real"):
        f = os.path.join(root, kind, "results.csv")
        if not os.path.exists(f):
            continue
        res = pd.read_csv(f)
        if kind == "real":
            inst = pd.read_csv(os.path.join(root, "real", "instances.csv"))
            res = res[res.inst.isin(set(inst[inst.status == "ok"].inst))]
        key = ["inst", "m"]
        orig = res[res.m >= 2].copy()
        kl_opt1 = orig[orig.rule == "exhaustive_kl"].set_index(key)["kl"]
        # original-sample statistics (same definition as Table A)
        o = orig.join(kl_opt1.rename("kl_opt"), on=key)
        o["ratio"] = np.where(o.kl_opt > 1e-12, o.kl / o.kl_opt, np.nan)
        o["reach"] = ((o.kl - o.kl_opt) <= o.dkl_se_vs_opt + 1e-12).astype(float)
        og = o.groupby(key + ["rule"]).agg(kl=("kl", "mean"), ratio=("ratio", "mean"), reach=("reach", "mean")).reset_index()
        # independent-sample statistics
        r = rs[rs.inst.isin(set(res.inst)) & (rs.m >= 2)].copy()
        r = r.assign(kl_opt=r.kl_optpart)
        r["ratio"] = np.where(r.kl_opt > 1e-12, r.kl / r.kl_opt, np.nan)
        r["reach"] = ((r.kl - r.kl_opt) <= r.dkl_se_vs_optpart + 1e-12).astype(float)
        ig = (r.groupby(key + ["rule", "seed", "set"]).agg(kl=("kl", "mean"), ratio=("ratio", "mean"), reach=("reach", "mean"))
              .reset_index().groupby(key + ["rule"]).agg(kl=("kl", "mean"), ratio=("ratio", "mean"), reach=("reach", "mean")).reset_index())
        # shift of the optimum
        kopt_ind = (rs[(rs.rule == "exhaustive_kl") & (rs.m >= 2) & rs.inst.isin(set(res.inst))]
                    .groupby(key).kl.mean())
        sh = (kopt_ind - kl_opt1.reindex(kopt_ind.index)).dropna()
        base = kl_opt1.reindex(sh.index).mean()
        # cluster bootstrap over mixtures for the shift
        by_inst = sh.groupby(level=0).apply(lambda s: s.to_numpy()).to_dict()
        base_by = kl_opt1.reindex(sh.index).groupby(level=0).apply(lambda s: s.to_numpy()).to_dict()
        keys = list(by_inst)
        rng = np.random.default_rng(20261130)
        boots = []
        for _ in range(1000):
            idx = rng.integers(0, len(keys), len(keys))
            boots.append(np.concatenate([by_inst[keys[i]] for i in idx]).mean())
        out["shift_" + kind] = {
            "n_instances_m_ge_2": int(len(sh)), "mean_kl_opt_E1": float(base),
            "mean_kl_opt_independent": float(kopt_ind.reindex(sh.index).mean()),
            "mean_shift_nats": float(sh.mean()), "shift_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "mean_shift_relative": float(sh.mean() / base)}
        stats = {}
        for rule in RULES:
            a, b = og[og.rule == rule], ig[ig.rule == rule]
            stats[rule] = {"orig": {"mean_kl": float(a.kl.mean()), "median_ratio": float(np.nanmedian(a.ratio)),
                                    "mean_ratio": float(np.nanmean(a.ratio)), "pct_opt": float(100 * a.reach.mean())},
                           "ind": {"mean_kl": float(b.kl.mean()), "median_ratio": float(np.nanmedian(b.ratio)),
                                   "mean_ratio": float(np.nanmean(b.ratio)), "pct_opt": float(100 * b.reach.mean())}}
        out["rules_" + kind] = stats
        # does any ranking change?
        rk = {}
        for metric, hb in (("mean_kl", False), ("mean_ratio", False), ("pct_opt", True)):
            ro = _rank({r_: stats[r_]["orig"][metric] for r_ in RULES}, hb)
            ri = _rank({r_: stats[r_]["ind"][metric] for r_ in RULES}, hb)
            # exhaustive-KL is the optimum by construction; compare the order of the remaining rules too
            ro2 = [x for x in ro if x != "exhaustive_kl"]
            ri2 = [x for x in ri if x != "exhaustive_kl"]
            rk[metric] = {"orig": ro, "ind": ri, "changed_all_rows": ro != ri, "changed_excluding_exhaustive_kl": ro2 != ri2}
        out["ranking_" + kind] = rk
        for rule in RULES:
            for which in ("orig", "ind"):
                rows_tab.append({"data": kind, "which": which, "rule": rule, **stats[rule][which]})
    json.dump(out, open(os.path.join(root, "selection_bias.json"), "w"), indent=2)
    pd.DataFrame(rows_tab).to_csv(os.path.join(root, "selection_bias_table.csv"), index=False)
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("shift", "ranking"))}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summarize"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="debug: ~N instances")
    ap.add_argument("--out", default=None, help="debug: write the rescore file under this dir instead of root")
    a = ap.parse_args()
    run(a.root, a.workers, a.limit) if a.mode == "run" else summarize(a.root)
