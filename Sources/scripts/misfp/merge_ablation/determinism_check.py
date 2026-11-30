#!/usr/bin/env python3
"""Part A: is the compression FUNCTION deterministic? (not the training pipeline)

    determinism_check.py run --root results/misfp/merge_ablation --out results/misfp/merge_ablation/determinism_full

For every offline instance (synthetic + real, every m) and for rule in {kl_greedy, delta_greedy}:
  1. PERM    100 seeded random permutations of the input component order; SHA-256 of the serialised
             packet (float32 AND float16) must equal the identity-order hash.
  2. FRESH   the identity-order hashes are recomputed in 3 separate Python processes (different
             PYTHONHASHSEED) and must equal the in-process hashes.
  3. DEVICE  inputs built from CUDA tensors must give the same hashes (ClassMixture moves everything to
             CPU; the pipeline merges on CPU: see merge_device in summary.json).
  4. BUDGET  the same three checks for compress_classes under a byte budget that forces CROSS-CLASS
             merges (classes of an edge pool / groups of 8 synthetic classes; budgets 80/60/40% of the
             unmerged packet).
Nothing here changes the canonical ordering; a mismatch is reported, never fixed.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, SRC)

from misfp import (ClassMixture, FeatureSpace, MixturePacket, compress_classes, make_generator,  # noqa: E402
                   serialize_packet)
from misfp.packets import CLASS_OVERHEAD_BYTES, component_nbytes  # noqa: E402

RULES = ("kl_greedy", "delta_greedy")
PRECS = ("float32", "float16")
N_PERM = 100
BUDGET_FRACS = (0.8, 0.6, 0.4)
GROUP = 8  # synthetic classes per budget packet


def _h(classes, d, prec):
    pk = MixturePacket(FeatureSpace("client_to_edge", d, (d,), "client_to_edge/local"), "src", 1, classes, prec)
    try:
        return hashlib.sha256(serialize_packet(pk)).hexdigest()
    except OverflowError:
        return "OVERFLOW"


def _perm(cm, gen):
    p = torch.randperm(cm.R, generator=gen)
    return ClassMixture(cm.class_id, cm.counts[p], cm.means[p], cm.variances[p], p.clone())


def _mk(arr, device=None):
    cm = ClassMixture(arr["cid"], arr["counts"], arr["means"], arr["variances"])
    if device is not None:  # rebuild from device tensors; ClassMixture must bring them back to CPU
        cm = ClassMixture(arr["cid"], arr["counts"].to(device), arr["means"].to(device), arr["variances"].to(device))
        assert cm.counts.device.type == "cpu" and cm.means.device.type == "cpu"
    return cm


def cap_case(arr, m, rule, perm_gen=None, device=None):
    cm = _mk(arr, device)
    if perm_gen is not None:
        cm = _perm(cm, perm_gen)
    out, _ = compress_classes({cm.class_id: cm}, m, rule=rule)
    return {prec: _h(out, cm.d, prec) for prec in PRECS}


def budget_case(arrs, frac, rule, perm_gen=None, device=None):
    classes = {a["cid"]: _mk(a, device) for a in arrs}
    if perm_gen is not None:
        classes = {c: _perm(cm, perm_gen) for c, cm in classes.items()}
    d = next(iter(classes.values())).d
    out = {}
    cross = 0
    for prec in PRECS:
        per = component_nbytes(d, prec)
        hlen = len(MixturePacket(FeatureSpace("client_to_edge", d, (d,), "client_to_edge/local"), "src", 1,
                                 classes, prec).header_bytes())

        def nbytes(cl, hlen=hlen, per=per):
            return 8 + hlen + sum(CLASS_OVERHEAD_BYTES + cm.R * per for cm in cl.values())
        budget = int(frac * nbytes(classes))
        got, rep = compress_classes(classes, None, budget, nbytes, per, rule=rule)
        out[prec] = _h(got, d, prec)
        if prec == "float32":
            cross = len({e.class_id for e in rep.events})
    return out, cross


def load_arrays(root, limit=None):
    items = []  # (kind, inst, arr)
    for kind in ("synthetic", "real"):
        f = os.path.join(root, kind, "mixtures.pt")
        if not os.path.exists(f):
            continue
        mix = torch.load(f, weights_only=False)
        for inst, m in mix.items():
            if not m:  # skipped real instance (R < 3) has an empty entry
                continue
            items.append((kind, inst, {"cid": 0, "counts": m["counts"], "means": m["means"], "variances": m["variances"]}))
    if limit:  # debug only: evenly spread subset keeps both data kinds and groups
        items = items[::max(1, len(items) // limit)]
    return items


def budget_groups(items):
    """Cross-class packets: real = classes of one (round, edge); synthetic = 8 consecutive classes of one cell."""
    groups = {}
    for kind, inst, arr in items:
        if kind == "real":  # real_r005_e3_c004
            key = ("real",) + tuple(inst.split("_")[1:3])
            cid = int(inst.split("_c")[-1])
        else:
            parts = inst.rsplit("_", 1)
            if parts[1].isdigit():
                key = ("syn", parts[0], int(parts[1]) // GROUP)
                cid = int(parts[1]) % GROUP
            else:  # bimodal_d1 / bimodal_d2: a single instance, no multi-class packet
                key, cid = ("syn", inst, 0), 0
        groups.setdefault(key, []).append(dict(arr, cid=cid))
    return {k: v for k, v in groups.items() if len(v) >= 2 and len({a["means"].shape[1] for a in v}) == 1}


def _ms_for(arr):
    return list(range(1, arr["counts"].shape[0]))


# ------------------------------------------------------------------ workers
def work_inst(task):
    """All cap-path checks of one instance (all m, both rules)."""
    torch.set_num_threads(1)
    inst, arr, use_cuda = task
    res = {"inst": inst, "checks": 0, "mism": {}, "overflow": 0, "ident": {}, "fail": []}
    for m in _ms_for(arr):
        for rule in RULES:
            ref = cap_case(arr, m, rule)
            for prec in PRECS:
                res["ident"]["%s|%d|%s|%s" % (inst, m, rule, prec)] = ref[prec]
                res["overflow"] += ref[prec] == "OVERFLOW"
            for k in range(N_PERM):
                got = cap_case(arr, m, rule, make_generator("merge_ablation_det", "perm", inst, k))
                for prec in PRECS:
                    res["checks"] += 1
                    if got[prec] != ref[prec]:
                        key = "%s|%s" % (rule, prec)
                        res["mism"][key] = res["mism"].get(key, 0) + 1
                        if len(res["fail"]) < 3:
                            res["fail"].append({"inst": inst, "m": m, "rule": rule, "prec": prec, "perm_k": k})
    return res


def work_group(task):
    torch.set_num_threads(1)
    key, arrs, use_cuda = task
    res = {"group": "|".join(map(str, key)), "checks": 0, "mism": {}, "cross_cases": 0, "cases": 0, "ident": {},
           "fail": []}
    for frac in BUDGET_FRACS:
        for rule in RULES:
            ref, cross = budget_case(arrs, frac, rule)
            res["cases"] += 1
            res["cross_cases"] += cross >= 2
            for prec in PRECS:
                res["ident"]["%s|%.1f|%s|%s" % (res["group"], frac, rule, prec)] = ref[prec]
            for k in range(N_PERM):
                got, _ = budget_case(arrs, frac, rule, make_generator("merge_ablation_det", "bperm", res["group"], k))
                for prec in PRECS:
                    res["checks"] += 1
                    if got[prec] != ref[prec]:
                        kk = "%s|%s" % (rule, prec)
                        res["mism"][kk] = res["mism"].get(kk, 0) + 1
                        if len(res["fail"]) < 3:
                            res["fail"].append({"group": res["group"], "frac": frac, "rule": rule, "prec": prec, "perm_k": k})
    return res


# ------------------------------------------------------------------ fresh-process digests
def digest_mode(root, out, limit=None):
    """Identity-order digests only (what FRESH compares); run in a separate process."""
    torch.set_num_threads(1)
    items = load_arrays(root, limit)
    lines = []
    for kind, inst, arr in items:
        for m in _ms_for(arr):
            for rule in RULES:
                ref = cap_case(arr, m, rule)
                for prec in PRECS:
                    lines.append("%s|%d|%s|%s\t%s" % (inst, m, rule, prec, ref[prec]))
    for key, arrs in budget_groups(items).items():
        g = "|".join(map(str, key))
        for frac in BUDGET_FRACS:
            for rule in RULES:
                ref, _ = budget_case(arrs, frac, rule)
                for prec in PRECS:
                    lines.append("%s|%.1f|%s|%s\t%s" % (g, frac, rule, prec, ref[prec]))
    open(out, "w").write("\n".join(sorted(lines)) + "\n")


def run(root, out, workers, limit=None):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    items = load_arrays(root, limit)
    use_cuda = torch.cuda.is_available()
    ctx = __import__("multiprocessing").get_context("spawn")
    groups = budget_groups(items)
    tasks = [(inst, arr, False) for kind, inst, arr in items]
    groups = budget_groups(items)
    gtasks = [(k, v, False) for k, v in groups.items()]
    cap_res, bud_res = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for i, r in enumerate(ex.map(work_inst, tasks, chunksize=4)):
            cap_res.append(r)
            if (i + 1) % 200 == 0:
                print("cap %d/%d %.0fs" % (i + 1, len(tasks), time.time() - t0), flush=True)
        for i, r in enumerate(ex.map(work_group, gtasks, chunksize=1)):
            bud_res.append(r)
    ident = {}
    for r in cap_res + bud_res:
        ident.update(r["ident"])
    # DEVICE: inputs from CUDA tensors (main process, one CUDA context)
    dev_checks = dev_mism = 0
    if use_cuda:
        dev = torch.device("cuda")
        for kind, inst, arr in items:
            for m in _ms_for(arr):
                for rule in RULES:
                    got = cap_case(arr, m, rule, device=dev)
                    for prec in PRECS:
                        dev_checks += 1
                        dev_mism += got[prec] != ident["%s|%d|%s|%s" % (inst, m, rule, prec)]
        for key, arrs in groups.items():
            g = "|".join(map(str, key))
            for frac in BUDGET_FRACS:
                for rule in RULES:
                    got, _ = budget_case(arrs, frac, rule, device=dev)
                    for prec in PRECS:
                        dev_checks += 1
                        dev_mism += got[prec] != ident["%s|%.1f|%s|%s" % (g, frac, rule, prec)]
    # FRESH: 3 separate interpreters
    digests = []
    for j, hs in enumerate(("0", "1", "random")):
        f = os.path.join(out, "fresh_digest_%d.tsv" % j)
        env = dict(os.environ, PYTHONHASHSEED=hs, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, os.path.abspath(__file__), "digest", "--root", root, "--out", f] + (["--limit", str(limit)] if limit else []), check=True, env=env)
        digests.append(dict(line.rstrip("\n").split("\t") for line in open(f) if line.strip()))
    fresh_mism = sum(1 for d in digests for k, v in ident.items() if d.get(k) != v) + sum(
        1 for d in digests[1:] for k, v in digests[0].items() if d.get(k) != v)
    # identity digests of the in-process run (raw output, hashed)
    pd.Series(ident, name="sha256").to_csv(os.path.join(out, "identity_digests.csv"), header=True)

    def agg(rs):
        t = {"checks": sum(r["checks"] for r in rs), "mismatches": sum(sum(r["mism"].values()) for r in rs),
             "by_rule_prec": {}}
        for r in rs:
            for k, v in r["mism"].items():
                t["by_rule_prec"][k] = t["by_rule_prec"].get(k, 0) + v
        return t
    cap, bud = agg(cap_res), agg(bud_res)
    fails = [f for r in cap_res + bud_res for f in r["fail"]]
    summary = {
        "n_instances_tested": len(items), "n_instance_m_cases": sum(len(_ms_for(a)) for _, _, a in items),
        "perms_per_instance": N_PERM, "rules": list(RULES), "precisions": list(PRECS),
        "cap_path": cap, "n_overflow_float16_identity": sum(r["overflow"] for r in cap_res),
        "budget_path": dict(bud, n_groups=len(gtasks), budgets=list(BUDGET_FRACS), n_cases=sum(r["cases"] for r in bud_res),
                            n_cases_with_cross_class_merges=sum(r["cross_cases"] for r in bud_res)),
        "fresh_processes": {"n_processes": 3, "n_hashes_each": len(digests[0]), "mismatches": fresh_mism},
        "device": {"cuda_available": use_cuda, "merge_device_in_pipeline": "cpu",
                   "why": "compress_classes only sees ClassMixture, whose __post_init__ moves counts/means/variances to CPU; "
                          "hierarchy_misfp.py calls compress_classes on deserialised packets and fit output (CPU)",
                   "cuda_input_checks": dev_checks, "cuda_input_mismatches": dev_mism},
        "total_mismatches": cap["mismatches"] + bud["mismatches"] + fresh_mism + dev_mism,
        "wall_s": time.time() - t0, "first_failures": fails[:10]}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    if summary["total_mismatches"]:
        print("MISMATCHES FOUND; first failures:", fails[:10])
        sys.exit(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "digest"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="debug: ~N instances")
    a = ap.parse_args()
    if a.mode == "digest":
        digest_mode(a.root, a.out, a.limit)
    else:
        run(a.root, a.out, a.workers, a.limit)
