"""Shared machinery for the merge-rule ablation (Sec. IV-B offline study).

One *instance* = one class mixture p (R components) reduced to m < R components by each rule.
Every rule is scored on the SAME Monte-Carlo samples drawn from p (common random numbers), so
differences between rules are paired. The exhaustive-KL optimum is, by construction, the minimum of
the estimator on those samples; a second, independent sample set (E2) is scored as a check on the
resulting selection bias.

Nothing here tunes anything: floors, sample sizes and seeds are fixed constants or derive from
``derive_seed`` of the instance id.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from misfp import (ClassMixture, FeatureSpace, MixturePacket, derive_seed, make_generator,  # noqa: E402
                   mixture_log_prob, sample_mixture, serialize_packet)
from misfp.merge import (_subset_stats, class_var_floor, exhaustive_merge, greedy_merge_to_cap,  # noqa: E402
                         merge_cost, merge_to_cap_traced, partition_cost_j, runnalls_costs,
                         subset_log_density)

N_MC = 20_000          # Monte-Carlo samples from p, shared by every rule on an instance
N_RANDOM_SEEDS = 20    # seeds for the random baseline, per instance
N_PERM = 3             # input permutations used for the determinism check
LOG_2PI = math.log(2 * math.pi)
RULES_MAIN = ("delta_greedy", "kl_greedy", "drop_smallest")


def pack_bytes(cm: ClassMixture) -> bytes:
    """Serialised packet of a single class (what would go on the wire)."""
    pk = MixturePacket(FeatureSpace("client_to_edge", cm.d, (cm.d,), "client_to_edge/local"),
                       "src", 1, {cm.class_id: cm}, "float32")
    return serialize_packet(pk)


def permuted(cm: ClassMixture, gen) -> ClassMixture:
    perm = torch.randperm(cm.R, generator=gen)
    return ClassMixture(cm.class_id, cm.counts[perm], cm.means[perm], cm.variances[perm], perm.clone())


def comp_logpdf(X, cm, floor):
    """[N, R] log(w_r) + log Normal(x | comp r) with floored variances."""
    v = torch.clamp(cm.variances, min=floor)
    out = []
    for r in range(cm.R):
        z = (X - cm.means[r]) ** 2 / v[r]
        out.append(torch.log(cm.weights[r]) - 0.5 * (cm.d * LOG_2PI + v[r].log().sum() + z.sum(1)))
    return torch.stack(out, 1)


class Ctx:
    """Everything that is shared by all rules scored on one mixture p."""

    def __init__(self, p: ClassMixture, seed_parts, heldout=None, n=N_MC):
        self.p = p.canonical()
        p = self.p
        self.n = n
        self.fl = class_var_floor(p)
        self.X, _ = sample_mixture(p, n, make_generator("merge_ablation", "E1", *seed_parts), self.fl)
        self.logp = mixture_log_prob(self.X, p, self.fl)
        self.X2, _ = sample_mixture(p, n, make_generator("merge_ablation", "E2", *seed_parts), self.fl)
        self.logp2 = mixture_log_prob(self.X2, p, self.fl)
        # region where p's smallest component dominates (posterior argmax under p)
        self.r_min = int(torch.argmin(p.weights))
        self.region = (comp_logpdf(self.X, p, self.fl).argmax(1) == self.r_min).double()
        self.pM = float(self.region.mean())
        self.mu_p, self.v_p = p.mixture_mean(), p.mixture_variance()
        self.s_p = self.v_p + self.mu_p ** 2
        self.heldout = heldout
        self.nll_p = (float(-mixture_log_prob(heldout, p, self.fl).mean()) / p.d
                      if heldout is not None else float("nan"))


def score(ctx: Ctx, q: ClassMixture, groups, dropped):
    """Metrics of reduced mixture q against p. Returns (row dict, per-sample log q on E1)."""
    p, n = ctx.p, ctx.n
    logq = mixture_log_prob(ctx.X, q, ctx.fl)
    diff = ctx.logp - logq
    kl = float(diff.mean())
    se = float(diff.std() / math.sqrt(n))
    kl2 = float((ctx.logp2 - mixture_log_prob(ctx.X2, q, ctx.fl)).mean())
    qM = float((torch.exp(logq - ctx.logp) * ctx.region).mean())
    mu_q, v_q = q.mixture_mean(), q.mixture_variance()
    s_q = v_q + mu_q ** 2
    row = {
        "kl": kl, "kl_se": se, "kl_e2": kl2,
        "j": (partition_cost_j(p, groups) if groups is not None and not dropped else float("nan")),
        "mean_err": float((mu_q - ctx.mu_p).norm() / ctx.v_p.sum().sqrt()),
        "second_err": float((s_q - ctx.s_p).norm() / ctx.s_p.norm()),
        "minority_ratio": (qM / ctx.pM) if ctx.pM > 0 else float("nan"),
        "q_maxw": float(q.weights.max()),
        "nll": (float(-mixture_log_prob(ctx.heldout, q, ctx.fl).mean()) / p.d
                if ctx.heldout is not None else float("nan")),
        "n_dropped": len(dropped or []),
    }
    return row, logq


def _groups_str(groups, dropped):
    s = "|".join(",".join(str(i) for i in sorted(g)) for g in sorted(groups, key=lambda g: min(g)))
    return s + (f"~drop:{','.join(str(i) for i in sorted(dropped))}" if dropped else "")


def run_instance(p: ClassMixture, inst_id: str, ms, heldout=None):
    """All rules, all m in ``ms`` on one mixture. Returns (results rows, determinism rows)."""
    torch.set_num_threads(1)
    ctx = Ctx(p, (inst_id,), heldout)
    p = ctx.p
    R, d = p.R, p.d
    # --- shared exhaustive tables (timed once, charged to every exhaustive call) ---
    t0 = time.perf_counter()
    cache = {"stats": _subset_stats(p)}
    t_stats = time.perf_counter() - t0
    t0 = time.perf_counter()
    cache["L"] = subset_log_density(p, cache["stats"], ctx.X, ctx.fl)
    t_L = time.perf_counter() - t0
    rows, det = [], []

    def base(m, rule, seed):
        return {"inst": inst_id, "d": d, "R": R, "m": m, "rule": rule, "seed": seed,
                "nll_p": ctx.nll_p, "pM": ctx.pM}

    for m in ms:
        out = {}

        def emit(rule, seed, q, groups, dropped, t, extra=None):
            r = base(m, rule, seed)
            sc, logq = score(ctx, q, groups, dropped)
            r.update(sc)
            r["runtime_s"] = t
            r["partition"] = _groups_str(groups, dropped)
            if extra:
                r.update(extra)
            out[(rule, seed)] = (r, logq)
            return r

        # exhaustive first: its estimator is the reference for paired SEs
        t0 = time.perf_counter()
        q, g, info = exhaustive_merge(p, m, "kl", samples=(ctx.X, ctx.logp), var_floor=ctx.fl, cache=cache)
        t_kl = time.perf_counter() - t0
        r = emit("exhaustive_kl", -1, q, g, [], t_kl + t_stats + t_L,
                 {"n_partitions": info["n_partitions"]})
        # integrity: table-based score used for the search == direct scoring of the library output
        r["table_vs_direct"] = abs(info["score"] - r["kl"])
        t0 = time.perf_counter()
        q, g, info = exhaustive_merge(p, m, "j", cache=cache)
        t_j = time.perf_counter() - t0
        emit("exhaustive_j", -1, q, g, [], t_j + t_stats, {"n_partitions": info["n_partitions"]})
        for rule in RULES_MAIN:
            t0 = time.perf_counter()
            q, g, dropped = merge_to_cap_traced(p, m, rule)
            t = time.perf_counter() - t0
            ref = greedy_merge_to_cap(p, m, select=rule)  # the production entry point must agree
            assert pack_bytes(ref) == pack_bytes(q), f"{rule}: traced loop != greedy_merge_to_cap"
            emit(rule, -1, q, g, dropped, t)
        for s in range(N_RANDOM_SEEDS):
            gen = make_generator("merge_ablation", "random", inst_id, m, s)
            t0 = time.perf_counter()
            q, g, dropped = merge_to_cap_traced(p, m, "random", gen)
            t = time.perf_counter() - t0
            ref = greedy_merge_to_cap(p, m, select="random", gen=make_generator("merge_ablation", "random", inst_id, m, s))
            assert pack_bytes(ref) == pack_bytes(q), "random: traced loop != greedy_merge_to_cap"
            emit("random", s, q, g, dropped, t)
        # paired SE of (rule - exhaustive_kl) on the shared samples
        logq_opt = out[("exhaustive_kl", -1)][1]
        for key, (r, logq) in out.items():
            r["dkl_se_vs_opt"] = float((logq_opt - logq).std() / math.sqrt(ctx.n))
            rows.append(r)

        # --- determinism: byte-identical packet under input permutation ---
        def perm_ok(fn, rule, seed=-1):
            ref = pack_bytes(fn(p))
            ok = 0
            for k in range(N_PERM):
                pp = permuted(p, make_generator("merge_ablation", "perm", inst_id, m, rule, k))
                ok += pack_bytes(fn(pp)) == ref
            det.append({"inst": inst_id, "m": m, "rule": rule, "n_perm": N_PERM, "n_identical": ok})

        perm_ok(lambda c: merge_to_cap_traced(c, m, "delta_greedy")[0], "delta_greedy")
        perm_ok(lambda c: merge_to_cap_traced(c, m, "kl_greedy")[0], "kl_greedy")
        perm_ok(lambda c: merge_to_cap_traced(c, m, "drop_smallest")[0], "drop_smallest")
        perm_ok(lambda c: merge_to_cap_traced(c, m, "random", make_generator("merge_ablation", "randperm", inst_id, m))[0],
                "random_fixed_seed")
        perm_ok(lambda c: exhaustive_merge(c, m, "j", cache=cache)[0], "exhaustive_j")
        perm_ok(lambda c: exhaustive_merge(c, m, "kl", samples=(ctx.X, ctx.logp), var_floor=ctx.fl,
                                           cache=cache)[0], "exhaustive_kl")
        distinct = {pack_bytes(out_q) for out_q in (
            merge_to_cap_traced(p, m, "random", make_generator("merge_ablation", "random", inst_id, m, s))[0]
            for s in range(N_RANDOM_SEEDS))}
        det.append({"inst": inst_id, "m": m, "rule": "random_across_seeds", "n_perm": N_RANDOM_SEEDS,
                    "n_identical": -1, "n_distinct": len(distinct)})  # distinct outputs over 20 seeds
    pairs = pair_candidates(ctx, cache, inst_id)
    return rows, det, pairs


def pair_candidates(ctx: Ctx, cache, inst_id):
    """Every candidate pair along the delta-greedy trajectory: Delta, Runnalls B, true KL increase.

    The trajectory is delta-greedy's own (R -> 2 components); at each state every pair of current
    groups is a candidate, and its KL increase is measured against the ORIGINAL p on the shared
    samples (KL(new partition) - KL(current partition))."""
    p, R = ctx.p, ctx.p.R
    N, M, V, _ = cache["stats"]
    L = cache["L"]
    lp = float(ctx.logp.mean())

    def kl_of(masks):
        return lp - float(torch.logsumexp(L[torch.tensor(masks)], 0).mean())

    rows = []
    for k in range(R, 1, -1):
        _, groups, _ = merge_to_cap_traced(p, k, "delta_greedy")
        masks = [sum(1 << i for i in g) for g in groups]
        st = ClassMixture(0, N[masks], M[masks], V[masks])
        B = runnalls_costs(st, ctx.fl)
        kl_cur = kl_of(masks)
        for a in range(k):
            for b in range(a + 1, k):
                new = [mk for t, mk in enumerate(masks) if t not in (a, b)] + [masks[a] | masks[b]]
                rows.append({"inst": inst_id, "d": p.d, "R": R, "step": R - k, "n_comp": k, "a": a, "b": b,
                             "delta": merge_cost(st.counts[a], st.means[a], st.variances[a],
                                                 st.counts[b], st.means[b], st.variances[b]),
                             "runnalls_B": float(B[a, b]), "kl_inc": kl_of(new) - kl_cur})
    return rows
