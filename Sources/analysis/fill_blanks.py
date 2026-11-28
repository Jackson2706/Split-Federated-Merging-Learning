#!/usr/bin/env python3
"""Values for the E-HSFP draft blanks: Table III (drift/coverage) and the Sec. VII-F paired tests.

Reads only results/<run_id>/{summary.json,oracle.csv,config.yaml,DONE} of the runs in fill_blanks.csv.
  python analysis/fill_blanks.py [--root results] [--seeds 0,1,2,3,4]
Writes analysis/out/{table3.tex,table3.csv,paired_tests.csv,consistency.csv} and appends to provenance.csv.
"""
import argparse
import csv
import json
import math
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# (block, label as in the draft, condition id)
T3_ROWS = [
    ("a", r"No replay ($\memcap=0, \stale=0$)", "T3a-noreplay"),
    ("a", r"Reference ($\memcap=20, \stale=0$)", "T3a-ref"),
    ("a", r"High masking ($\dropoutp_{\mathrm{train}}=0.5, \stale=0$)", "T3a-mask"),
    ("a", r"High staleness ($\memcap=20, \stale=10$)", "T3a-stale"),
    ("b", r"No replay ($\memcap=0, \stale=0$)", "T3b-noreplay"),
    ("b", r"Reference ($\memcap=20, \stale=0$)", "T3b-ref"),
    ("b", r"High staleness ($\memcap=20, \stale=10$)", "T3b-stale"),
]
PAIRS = [("reference", "T3a-ref", "LW-ref"), ("masking", "T3a-mask", "LW-mask"),
         ("staleness", "T3a-stale", "LW-stale")]
# Reported in the draft (Table IV / V(a)), mean and std over five runs.
DRAFT_FULL = {"T3a-ref": (56.07, 0.89), "T3a-mask": (55.13, 1.07), "T3a-stale": (53.47, 1.37)}
DRAFT_LW = {"LW-ref": (55.36, 0.93), "LW-mask": (54.63, 1.07), "LW-stale": (52.89, 1.31)}


def mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, sd


def run_dir(root, cond, seed):
    return os.path.join(root, f"{cond}_s{seed}")


def oracle_rounds(d):
    try:
        with open(os.path.join(d, "oracle.csv")) as fh:
            return {int(r["round"]) for r in csv.DictReader(fh)}
    except FileNotFoundError:
        return set()


def load(root, cond, seeds, max_round=None):
    """Finished runs; with max_round, a run counts once its oracle has logged round max_round
    (the 200-round gate run supplies T3a-ref seed 0 this way, before its DONE)."""
    runs = []
    for s in seeds:
        d = run_dir(root, cond, s)
        done = os.path.exists(os.path.join(d, "DONE"))
        if max_round is not None:
            if max_round not in oracle_rounds(d):
                continue
        elif not done:
            continue
        sp = os.path.join(d, "summary.json")
        runs.append({"seed": s, "dir": d, "id": os.path.basename(d),
                     "summary": json.load(open(sp)) if os.path.exists(sp) else {}})
    have = [r["seed"] for r in runs]
    if have != list(seeds):
        sys.exit(f"FAIL: {cond} has seeds {have}, expected {list(seeds)}")
    return runs


def time_avg(d, tier, max_round=None):
    """Round average of (learner-mean kappa, learner-mean Delta_proto) over all oracle rounds
    (rounds <= max_round when given)."""
    by_round = {}
    with open(os.path.join(d, "oracle.csv")) as fh:
        for r in csv.DictReader(fh):
            if max_round is not None and int(r["round"]) > max_round:
                continue
            if r["tier"] == tier:
                by_round.setdefault(int(r["round"]), []).append(r)
    if not by_round:
        sys.exit(f"FAIL: {d}/oracle.csv has no '{tier}' rows")
    ks, ds = [], []
    for rows in by_round.values():
        k = [float(r["kappa"]) for r in rows if r["kappa"] not in ("", "nan")]
        g = [float(r["delta_proto"]) for r in rows if r["delta_proto"] not in ("", "nan")]
        if k:
            ks.append(sum(k) / len(k))
        if g:
            ds.append(sum(g) / len(g))
    return 100 * sum(ks) / len(ks), sum(ds) / len(ds), len(by_round)


def acc(run):
    return 100 * float(run["summary"]["test_accuracy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-round", type=int, default=60, help="Table III: oracle rounds <= this")
    ap.add_argument("--paired", action="store_true", help="also run the Full-vs-LW paired tests")
    ap.add_argument("--gate", action="store_true", help="only report the reproduction gate")
    a = ap.parse_args()
    if a.gate:
        d = run_dir(a.root, "T3a-ref", 0)
        if not os.path.exists(os.path.join(d, "DONE")):
            sys.exit("gate run T3a-ref_s0 not finished")
        v = 100 * float(json.load(open(os.path.join(d, "summary.json")))["test_accuracy"])
        m, sd = DRAFT_FULL["T3a-ref"]
        print(f"gate: T3a-ref_s0 test accuracy {v:.2f} vs draft {m} +- {sd}: "
              + ("PASS" if abs(v - m) <= sd else "FAIL"))
        return
    seeds = [int(s) for s in a.seeds.split(",")]
    os.makedirs(OUT, exist_ok=True)
    prov = []

    # ---- Table III
    t3 = []
    for block, label, cond in T3_ROWS:
        runs = load(a.root, cond, seeds, max_round=a.max_round)
        vals = {"ke": [], "de": [], "kg": [], "dg": []}
        for r in runs:
            ke, de, _ = time_avg(r["dir"], "edge", a.max_round)
            kg, dg, _ = time_avg(r["dir"], "cloud", a.max_round)
            for k, v in zip(vals, (ke, de, kg, dg)):
                vals[k].append(v)
        row = {k: mean_std(v) for k, v in vals.items()}
        t3.append((block, label, cond, row))
        ids = ";".join(r["id"] for r in runs)
        for k, name in [("ke", "kappa_e"), ("de", "Delta_e"), ("kg", "kappa_g"), ("dg", "Delta_g")]:
            prov.append(["experiments.tex tab:drift_coverage", f"{cond} {name}",
                         "%.4f +- %.4f" % row[k], ids, f"oracle.csv average over rounds <= {a.max_round}; mean+-std over seeds"])

    def cell(ms, nd):
        return f"{ms[0]:.{nd}f} {{\\scriptsize $\\pm$ {ms[1]:.{nd}f}}}"

    with open(os.path.join(OUT, "table3.tex"), "w") as fh, open(os.path.join(OUT, "table3.csv"), "w") as fc:
        w = csv.writer(fc)
        w.writerow(["block", "condition", "kappa_e", "kappa_e_sd", "Delta_e", "Delta_e_sd",
                    "kappa_g", "kappa_g_sd", "Delta_g", "Delta_g_sd", "n"])
        for block, label, cond, row in t3:
            fh.write(f"% {cond}\n{label}\n& {cell(row['ke'], 1)}\n& {cell(row['de'], 2)}\n"
                     f"& {cell(row['kg'], 1)}\n& {cell(row['dg'], 2)} \\\\\n\n")
            w.writerow([block, cond] + [f"{x:.4f}" for k in ("ke", "de", "kg", "dg") for x in row[k]]
                       + [len(seeds)])

    # ---- paired tests (Full minus LW, same seeds)
    pt, cons = [], []
    for name, full, lw in (PAIRS if a.paired else []):
        fr = {r["seed"]: acc(r) for r in load(a.root, full, seeds)}
        lr = {r["seed"]: acc(r) for r in load(a.root, lw, seeds)}
        d = [fr[s] - lr[s] for s in seeds]
        m, sd = mean_std(d)
        n = len(d)
        h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        p = stats.ttest_rel([fr[s] for s in seeds], [lr[s] for s in seeds]).pvalue
        fm, fs = mean_std(list(fr.values()))
        lm, ls = mean_std(list(lr.values()))
        pt.append([name, full, lw, n, f"{m:.2f}", f"{sd:.2f}", f"{m - h:.2f}", f"{m + h:.2f}", f"{p:.3f}",
                   f"{fm:.2f}", f"{fs:.2f}", f"{lm:.2f}", f"{ls:.2f}"])
        ids = ";".join(f"{c}_s{s}" for c in (full, lw) for s in seeds)
        prov.append(["experiments.tex sec VII-F", f"p ({name})", f"{p:.3f}", ids, "scipy ttest_rel, two-sided"])
        prov.append(["experiments.tex sec VII-F", f"mean diff ({name})", f"{m:.2f}", ids, "Full minus LW, pp"])
        for cond, (dm, dsd), mm, ss in [(full, DRAFT_FULL[full], fm, fs), (lw, DRAFT_LW[lw], lm, ls)]:
            agree = abs(mm - dm) <= dsd
            cons.append([cond, f"{mm:.2f}", f"{ss:.2f}", dm, dsd, "agree (within 1 draft std)" if agree
                         else "DISAGREE"])
    with open(os.path.join(OUT, "paired_tests.csv"), "w") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "full", "lw", "n", "mean_diff", "sd_diff", "ci95_lo", "ci95_hi", "p_two_sided",
                    "full_mean", "full_sd", "lw_mean", "lw_sd"])
        w.writerows(pt)
    with open(os.path.join(OUT, "consistency.csv"), "w") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "new_mean", "new_sd", "draft_mean", "draft_sd", "verdict"])
        w.writerows(cons)

    pfile = os.path.join(OUT, "provenance.csv")
    new = not os.path.exists(pfile)
    with open(pfile, "a") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["location", "symbol", "value", "source", "commit", "note"])
        for loc, sym, val, src, note in prov:
            w.writerow([loc, sym, val, src, "", note])

    for row in pt:
        print("paired", row)
    for row in cons:
        print("consistency", row)
    print(open(os.path.join(OUT, "table3.tex")).read())


if __name__ == "__main__":
    main()
