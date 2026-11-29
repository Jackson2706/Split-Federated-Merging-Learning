"""Real class mixtures for the offline merge-rule study.

Source: the dump written by a MiSFP-K4 CIFAR-100 Dir(0.1) run (misfp_dump_dir): per-client
features and, per edge, the pooled edge-INPUT mixtures with the source packet of each component.

Instance = (round, edge, class). The client-side mixtures are rebuilt exactly as MiSFP builds them
(fit_class_mixture, the run's own FitConfig, canonical order, same pooling) but on a seeded 70% of
each client's local features of that class; the other 30% is held out for NLL scoring. If the pool
has more than 10 components, clients are subsampled (seeded random order, keep a client if the
running total stays <= 10). Pools with R < 3 are skipped (m ranges over 1..R-1, so R = 2 gives only
the trivial collapse). NLL is computed only if >= 8 held-out features exist (instances are never
dropped for that reason).

    real_instances.py check --dump DIR      # refit on 100% and compare with the dumped mixtures
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mablib as ml  # noqa: E402
from misfp import FitConfig, fit_class_mixture, make_generator  # noqa: E402
from misfp.packets import concat_mixtures  # noqa: E402

MAX_R = 10
MIN_R = 3
HOLDOUT_FRAC = 0.30
MIN_HELDOUT_FOR_NLL = 8


def _load(path):
    return torch.load(path, weights_only=False)


def build_jobs(dump):
    jobs = []
    for rdir in sorted(glob.glob(os.path.join(dump, "r*"))):
        for ef in sorted(glob.glob(os.path.join(rdir, "edge_*.pt"))):
            e = _load(ef)
            for c, v in sorted(e["classes"].items()):
                cids = sorted({int(e["sources"][pi].split("_")[1]) for pi in v["src"]})
                jobs.append({"dir": rdir, "round": e["round"], "edge": e["edge"], "cls": int(c),
                             "clients": cids, "seed": e["seed"], "fit_cfg": e["fit_cfg"],
                             "R_full": len(v["counts"])})
    return jobs


def _client_fit(job, cid, frac_holdout):
    cfg = FitConfig(**job["fit_cfg"])
    f = _load(os.path.join(job["dir"], "client_%04d.pt" % cid))
    X = f["X"][f["y"] == job["cls"]].double()
    n = X.shape[0]
    perm = torch.randperm(n, generator=make_generator(job["seed"], "ablation_split", job["round"], cid, job["cls"]))
    n_ho = int(np.floor(frac_holdout * n + 0.5))
    tr, ho = X[perm[n_ho:]], X[perm[:n_ho]]
    if tr.shape[0] == 0:
        return None
    cm, _ = fit_class_mixture(tr, job["cls"], cfg, make_generator(job["seed"], "ablation_fit", job["round"], cid, job["cls"]))
    return cm, ho, n


def work_real(job):
    torch.set_num_threads(1)
    inst = "real_r%03d_e%d_c%03d" % (job["round"], job["edge"], job["cls"])
    info = {"inst": inst, "kind": "real", "regime": "real", "round": job["round"], "edge": job["edge"],
            "cls": job["cls"], "n_clients_total": len(job["clients"]), "R_full_dump": job["R_full"]}
    fits = [(cid, _client_fit(job, cid, HOLDOUT_FRAC)) for cid in job["clients"]]
    fits = [(cid, r) for cid, r in fits if r is not None]
    order = torch.randperm(len(fits), generator=make_generator(job["seed"], "ablation_sub", job["round"], job["edge"], job["cls"]))
    chosen, tot = [], 0
    for i in order.tolist():
        Ri = fits[i][1][0].R
        if tot + Ri <= MAX_R:
            chosen.append(i)
            tot += Ri
    chosen.sort()
    info.update(n_clients_used=len(chosen), R=tot, status="ok")
    if tot < MIN_R:
        info["status"] = "skipped_R_lt_%d" % MIN_R
        return info, [], [], [], {}
    p = concat_mixtures([fits[i][1][0] for i in chosen])
    ho = torch.cat([fits[i][1][1] for i in chosen])
    info.update(d=p.d, min_weight=float(p.weights.min()), heldout_n=int(ho.shape[0]),
                n_train=float(p.counts.sum()))
    heldout = ho if ho.shape[0] >= MIN_HELDOUT_FOR_NLL else None
    rows, det, pairs = ml.run_instance(p, inst, list(range(1, p.R)), heldout)
    for r in rows:
        r.update(kind="real", regime="real", round=job["round"])
    return info, rows, det, pairs, {"counts": p.counts, "means": p.means, "variances": p.variances,
                                    "heldout": ho}


def check(dump, out):
    """Refit every dumped client class on 100% of its features with the generator the run used and
    compare with the dumped pooled mixtures. Proves the rebuild path equals what MiSFP built."""
    worst, n = {"counts": 0.0, "means": 0.0, "variances": 0.0}, 0
    mism = 0
    for job in build_jobs(dump):
        e = _load(os.path.join(job["dir"], "edge_%02d.pt" % job["edge"]))
        v = e["classes"][job["cls"]]
        cfg = FitConfig(**e["fit_cfg"])
        comps = {"counts": [], "means": [], "variances": []}
        for pi in sorted(set(v["src"])):
            cid = int(e["sources"][pi].split("_")[1])
            f = _load(os.path.join(job["dir"], "client_%04d.pt" % cid))
            X = f["X"][f["y"] == job["cls"]].double()
            cm, _ = fit_class_mixture(X, job["cls"], cfg, make_generator(e["seed"], "client_fit", e["round"], cid, job["cls"]))
            # the packet is float32 on the wire; the dump holds the pooled float64 mixtures as built
            comps["counts"].append(cm.counts); comps["means"].append(cm.means); comps["variances"].append(cm.variances)
        got = {k: torch.cat(vs) for k, vs in comps.items()}
        ref = {"counts": v["counts"], "means": v["means"], "variances": v["variances"]}
        if got["counts"].shape != ref["counts"].shape:
            mism += 1
            continue
        for k in worst:
            worst[k] = max(worst[k], float((got[k] - ref[k]).abs().max()))
        n += 1
    res = {"n_class_pools_compared": n, "n_shape_mismatch": mism, "max_abs_diff": worst}
    json.dump(res, open(out, "w"), indent=2)
    print(res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["check"])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    check(a.dump, a.out)
