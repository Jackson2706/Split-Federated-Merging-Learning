#!/usr/bin/env python3
"""Offline merge-rule study (Sec. IV-B). CPU only, no training.

    offline_study.py synth --out results/misfp/merge_ablation/synthetic [--workers 16]
    offline_study.py real  --dump DIR --out results/misfp/merge_ablation/real [--workers 16]

Writes RAW per-row CSVs only (results.csv, determinism.csv, pairs.csv, instances.csv) plus the
mixtures themselves (mixtures.pt). All tables/figures are computed from these by make_tables.py.

Synthetic design (fixed a priori, nothing tuned): d in {2,8,32}, R in {4,6,8}, every m in 1..R-1,
three regimes, 50 mixtures per (d, R, regime) (each mixture is reduced to every m, so a
(d,R,regime,m) cell has 50 independent instances), plus the bimodal case of
scripts/misfp/synthetic_diagnostic.py (1-D and 2-D).
    separated   typical pairwise Mahalanobis distance of means 8   weights ~ Dirichlet(5)
    overlapping typical pairwise Mahalanobis distance of means 1.5 weights ~ Dirichlet(5)
    imbalanced  typical pairwise Mahalanobis distance of means 4   one component has weight U(.01,.05)
Per-dim component variance exp(0.3 z), z~N(0,1); total count 1000.
"""
import argparse
import csv
import importlib.util
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mablib as ml  # noqa: E402
from misfp import ClassMixture, FitConfig, derive_seed, fit_class_mixture, make_generator  # noqa: E402
from misfp.packets import concat_mixtures  # noqa: E402

DS, RS = (2, 8, 32), (4, 6, 8)
REGIMES = {"separated": 8.0, "overlapping": 1.5, "imbalanced": 4.0}
PER_CELL = 50
TOTAL_COUNT = 1000.0


def synth_mixture(d, R, regime, idx):
    rng = np.random.default_rng(derive_seed("merge_ablation", "synth", d, R, regime, idx))
    if regime == "imbalanced":
        w_min = rng.uniform(0.01, 0.05)
        w = np.concatenate([[w_min], (1 - w_min) * rng.dirichlet(5.0 * np.ones(R - 1))])
        w = w[rng.permutation(R)]
    else:
        w = rng.dirichlet(5.0 * np.ones(R))
    a = REGIMES[regime] / np.sqrt(2 * d)
    mu = a * rng.standard_normal((R, d))
    v = np.exp(0.3 * rng.standard_normal((R, d)))
    return ClassMixture(0, torch.tensor(w * TOTAL_COUNT), torch.tensor(mu), torch.tensor(v))


def bimodal_mixture(dims):
    spec = importlib.util.spec_from_file_location(
        "synthetic_diagnostic", os.path.join(ml.SRC, "scripts", "misfp", "synthetic_diagnostic.py"))
    sd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sd)
    gen = make_generator(sd.SEED, "data", dims)
    clients = [sd.true_samples(sd.N_PER_CLIENT, gen, dims) for _ in range(sd.N_CLIENT)]
    cfg = FitConfig(k=2)
    local = [fit_class_mixture(X, 0, cfg, make_generator(sd.SEED, "fit", dims, i))[0]
             for i, X in enumerate(clients)]
    return concat_mixtures(local)  # the 'retained' pool of the diagnostic (R = 8 comps)


def synth_jobs():
    jobs = []
    for d, R, regime in itertools.product(DS, RS, REGIMES):
        for idx in range(PER_CELL):
            jobs.append((f"syn_d{d}_R{R}_{regime}_{idx:02d}", "synthetic", regime, d, R, idx))
    for dims in (1, 2):
        jobs.append((f"bimodal_d{dims}", "bimodal", "bimodal", dims, -1, 0))
    return jobs


def work_synth(job):
    inst, kind, regime, d, R, idx = job
    p = bimodal_mixture(d) if kind == "bimodal" else synth_mixture(d, R, regime, idx)
    info = {"inst": inst, "kind": kind, "regime": regime, "d": p.d, "R": p.R,
            "min_weight": float(p.weights.min()), "heldout_n": 0}
    t0 = time.perf_counter()
    rows, det, pairs = ml.run_instance(p, inst, list(range(1, p.R)))
    info["wall_s"] = time.perf_counter() - t0
    for r in rows:
        r.update(kind=kind, regime=regime)
    return info, rows, det, pairs, {"counts": p.counts, "means": p.means, "variances": p.variances}


def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def run_pool(fn, jobs, workers, out):
    infos, rows, det, pairs, mix = [], [], [], [], {}
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        for info, r, dt, pr, m in ex.map(fn, jobs, chunksize=1):
            infos.append(info); rows += r; det += dt; pairs += pr; mix[info["inst"]] = m
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    write_csv(os.path.join(out, "instances.csv"), infos)
    write_csv(os.path.join(out, "results.csv"), rows)
    write_csv(os.path.join(out, "determinism.csv"), det)
    write_csv(os.path.join(out, "pairs.csv"), pairs)
    torch.save(mix, os.path.join(out, "mixtures.pt"))
    print("wrote", out, "rows:", len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["synth", "real"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N jobs only")
    a = ap.parse_args()
    if a.mode == "synth":
        jobs = synth_jobs()
        if a.limit:
            jobs = jobs[:a.limit]
        run_pool(work_synth, jobs, a.workers, a.out)
    else:
        import real_instances
        jobs = real_instances.build_jobs(a.dump)
        if a.limit:
            jobs = jobs[:a.limit]
        run_pool(real_instances.work_real, jobs, a.workers, a.out)


if __name__ == "__main__":
    main()
