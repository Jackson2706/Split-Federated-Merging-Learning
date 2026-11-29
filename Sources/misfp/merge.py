"""Mixture-preserving merging and budget-adaptive compression.

Merge cost (heuristic, not a guarantee of minority-mode preservation):

    W2^2(a, b)      = ||mu_a - mu_b||^2 + ||sqrt(v_a) - sqrt(v_b)||^2
    merge_cost(a,b) = n_a n_b / (n_a + n_b) * W2^2(a, b)

Merging uses exact empirical moment pooling with population variances:

    n  = n_a + n_b
    mu = (n_a mu_a + n_b mu_b) / n
    v  = [n_a (v_a + (mu_a - mu)^2) + n_b (v_b + (mu_b - mu)^2)] / n

so total count, mean and per-dimension second moment of the class are unchanged
by any sequence of merges.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch

from .packets import ClassMixture, concat_mixtures


def pool_two(n_a, mu_a, v_a, n_b, mu_b, v_b):
    n = n_a + n_b
    mu = (n_a * mu_a + n_b * mu_b) / n
    v = (n_a * (v_a + (mu_a - mu) ** 2) + n_b * (v_b + (mu_b - mu) ** 2)) / n
    return n, mu, v


def w2_squared(mu_a, v_a, mu_b, v_b) -> float:
    return float(((mu_a - mu_b) ** 2).sum() + ((v_a.sqrt() - v_b.sqrt()) ** 2).sum())


def merge_cost(n_a, mu_a, v_a, n_b, mu_b, v_b) -> float:
    n_a, n_b = float(n_a), float(n_b)
    return n_a * n_b / (n_a + n_b) * w2_squared(mu_a, v_a, mu_b, v_b)


def _pairwise_costs(cm: ClassMixture) -> torch.Tensor:
    """[R, R] merge-cost matrix (upper triangle meaningful)."""
    n = cm.counts
    mu = cm.means
    sd = cm.variances.sqrt()
    dmu = torch.cdist(mu, mu) ** 2
    dsd = torch.cdist(sd, sd) ** 2
    harm = (n[:, None] * n[None, :]) / (n[:, None] + n[None, :])
    return harm * (dmu + dsd)


def best_pair(cm: ClassMixture):
    """Smallest-cost pair (i < j) of a CANONICAL mixture, deterministic ties."""
    if cm.R < 2:
        return None
    C = _pairwise_costs(cm)
    best = None
    for i in range(cm.R):
        for j in range(i + 1, cm.R):
            key = (float(C[i, j]), i, j)
            if best is None or key < best:
                best = key
    return best


def barycenter_two(n_a, mu_a, v_a, n_b, mu_b, v_b):
    """Count-weighted 2-Wasserstein barycentre of two diagonal Gaussians.

    mean = weighted mean of means, std = weighted mean of stds. Unlike moment pooling it does
    NOT preserve the second moment: the spread between the two means is dropped."""
    n = n_a + n_b
    w = n_a / n
    mu = w * mu_a + (1 - w) * mu_b
    sd = w * v_a.sqrt() + (1 - w) * v_b.sqrt()
    return n, mu, sd ** 2


MERGE_RULES = ("moment", "barycenter")


def _merge_pair_raw(cm: ClassMixture, i: int, j: int, rule: str = "moment") -> ClassMixture:
    """Pool components i and j; the merged component is appended LAST (not canonicalised)."""
    fn = pool_two if rule == "moment" else barycenter_two
    n, mu, v = fn(cm.counts[i], cm.means[i], cm.variances[i],
                  cm.counts[j], cm.means[j], cm.variances[j])
    keep = [r for r in range(cm.R) if r not in (i, j)]
    k = torch.tensor(keep, dtype=torch.long)
    return ClassMixture(cm.class_id,
                        torch.cat([cm.counts[k], n.reshape(1)]),
                        torch.cat([cm.means[k], mu[None]]),
                        torch.cat([cm.variances[k], v[None]]))


def merge_pair(cm: ClassMixture, i: int, j: int, rule: str = "moment") -> ClassMixture:
    return _merge_pair_raw(cm, i, j, rule).canonical()


@dataclass
class MergeEvent:
    class_id: int
    cost: float
    n_a: float
    n_b: float
    bytes_saved: int


@dataclass
class CompressionReport:
    status: str = "ok"  # ok | infeasible
    bytes_before: Optional[int] = None
    bytes_after: Optional[int] = None
    budget_bytes: Optional[int] = None
    per_class_cap: Optional[int] = None
    events: List[MergeEvent] = field(default_factory=list)
    components_before: int = 0
    components_after: int = 0

    def summary(self, classes: Dict[int, ClassMixture]) -> dict:
        multi = [cm for cm in classes.values() if cm.R >= 2]
        minority = [float(cm.weights.min()) for cm in multi]
        Rs = [cm.R for cm in classes.values()]
        return {
            "status": self.status,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "budget_bytes": self.budget_bytes,
            "per_class_cap": self.per_class_cap,
            "merges": len(self.events),
            "merge_cost_total": float(sum(e.cost for e in self.events)),
            "merge_cost_max": float(max((e.cost for e in self.events), default=0.0)),
            "components_before": self.components_before,
            "components_after": self.components_after,
            "classes": len(classes),
            "mean_components_per_class": (sum(Rs) / len(Rs)) if Rs else 0.0,
            "max_components_per_class": max(Rs) if Rs else 0,
            "frac_classes_multimodal": (len(multi) / len(classes)) if classes else 0.0,
            "mean_minority_mass": (sum(minority) / len(minority)) if minority else None,
        }


# ---------------------------------------------------------------------------------------------
# Merge-rule ablation (Sec. IV-B).  ``delta_greedy`` is the production rule; the others exist so
# that measurements can say how good it is.  Every pairwise rule merges with the SAME exact moment
# pooling (pool_two), so rules differ only in WHICH components they combine.
# ---------------------------------------------------------------------------------------------
SELECT_RULES = ("delta_greedy", "random", "kl_greedy", "drop_smallest", "exhaustive")
PAIRWISE_RULES = ("delta_greedy", "random", "kl_greedy")
EXHAUSTIVE_MAX_R = 10
# Whether a rule keeps total count, mean and diagonal second moment of the class. drop_smallest
# deletes mass, so it cannot (that is why it is in the ablation).
RULE_PRESERVES_MOMENTS = {"delta_greedy": True, "random": True, "kl_greedy": True,
                          "drop_smallest": False, "exhaustive": True}
# Same defaults as FitConfig.nll_rel_var_floor / nll_abs_var_floor (asserted equal in the tests;
# fit.py imports this module so the constants cannot be imported from there).
VAR_REL_FLOOR = 1e-2
VAR_ABS_FLOOR = 1e-6
LOG_2PI = 1.8378770664093453  # log(2 pi)


def class_var_floor(cm: ClassMixture, rel: float = VAR_REL_FLOOR, abs_: float = VAR_ABS_FLOOR) -> float:
    """The fit.nll_var_floor rule: max(abs, rel * mean per-dim variance of the class).

    The class variance is the mixture's total variance, which equals the variance of the data the
    mixture was fitted on and is invariant under moment-preserving merges."""
    return max(abs_, rel * float(cm.mixture_variance().mean()))


def _check_pooling(pooling: str, arg: str) -> None:
    # merge_pair treats anything that is not "moment" as the barycentre, so a selection-rule name
    # passed to a pooling argument would silently change the pooling. Fail loudly instead.
    if pooling not in MERGE_RULES:
        raise ValueError(f"{arg}={pooling!r} is not a pooling rule {MERGE_RULES}; "
                         f"selection rules go in select= (greedy_merge_to_cap) / rule= (compress_classes)")


def _check_rule(rule: str) -> None:
    if rule not in SELECT_RULES:
        raise ValueError(f"unknown merge selection rule {rule!r}; expected one of {SELECT_RULES}")


def runnalls_costs(cm: ClassMixture, floor: Optional[float] = None) -> torch.Tensor:
    """[R, R] Runnalls (2007) KL upper bound for merging each pair (upper triangle meaningful).

    B(i,j) = 1/2 [ (n_i+n_j) log det S_ij - n_i log det S_i - n_j log det S_j ]  with diagonal S,
    S_ij the moment-pooled covariance; variances are floored before the logs."""
    fl = class_var_floor(cm) if floor is None else float(floor)
    n, mu, v = cm.counts, cm.means, cm.variances
    ni, nj = n[:, None, None], n[None, :, None]
    tot = ni + nj
    mij = (ni * mu[:, None, :] + nj * mu[None, :, :]) / tot
    vij = (ni * (v[:, None, :] + (mu[:, None, :] - mij) ** 2)
           + nj * (v[None, :, :] + (mu[None, :, :] - mij) ** 2)) / tot
    ld_ij = vij.clamp_min(fl).log().sum(-1)
    ld = v.clamp_min(fl).log().sum(-1)
    return 0.5 * (tot[..., 0] * ld_ij - n[:, None] * ld[:, None] - n[None, :] * ld[None, :])


def kl_best_pair(cm: ClassMixture):
    """Smallest-B pair (i < j) of a CANONICAL mixture, deterministic ties (as best_pair)."""
    if cm.R < 2:
        return None
    C = runnalls_costs(cm)
    best = None
    for i in range(cm.R):
        for j in range(i + 1, cm.R):
            key = (float(C[i, j]), i, j)
            if best is None or key < best:
                best = key
    return best


def random_pair(cm: ClassMixture, gen: torch.Generator):
    """Uniformly random pair (i < j) of a CANONICAL mixture; cost reported is Delta (for logs)."""
    if cm.R < 2:
        return None
    k = int(torch.randint(cm.R * (cm.R - 1) // 2, (1,), generator=gen))
    for i in range(cm.R - 1):
        span = cm.R - 1 - i
        if k < span:
            j = i + 1 + k
            return (merge_cost(cm.counts[i], cm.means[i], cm.variances[i],
                               cm.counts[j], cm.means[j], cm.variances[j]), i, j)
        k -= span
    raise AssertionError("unreachable")


def select_pair(cm: ClassMixture, rule: str, gen: Optional[torch.Generator] = None):
    """(cost, i, j) chosen by a pairwise rule on a canonical mixture, or None if R < 2."""
    if rule == "delta_greedy":
        return best_pair(cm)
    if rule == "kl_greedy":
        return kl_best_pair(cm)
    if rule == "random":
        if gen is None:
            raise ValueError("rule 'random' needs a seeded torch.Generator (gen=...)")
        return random_pair(cm, gen)
    raise ValueError(f"{rule!r} is not a pairwise rule")


def drop_smallest_step(cm: ClassMixture):
    """Delete the smallest-count component of a canonical mixture and renormalise.

    NOT moment preserving (by design). Counts are rescaled so the class's total count is kept
    (weights renormalise to sum 1 either way). Returns (new canonical mixture, dropped index in
    the input, dropped count)."""
    r = cm.R - 1  # canonical order is by -count, so the last component is a smallest one
    keep = torch.arange(cm.R - 1, dtype=torch.long)
    scale = cm.counts.sum() / cm.counts[keep].sum()
    out = ClassMixture(cm.class_id, cm.counts[keep] * scale, cm.means[keep], cm.variances[keep])
    return out.canonical(), r, float(cm.counts[r])


def merge_to_cap_traced(cm: ClassMixture, cap: int, rule: str = "delta_greedy",
                        gen: Optional[torch.Generator] = None, pooling: str = "moment",
                        events=None, component_bytes: int = 0):
    """Reduce ``cm`` to ``cap`` components with a selection rule, tracking the partition.

    Returns (reduced canonical mixture, groups, dropped) where ``groups[r]`` lists the INPUT
    component indices pooled into output component r and ``dropped`` lists input indices deleted by
    ``drop_smallest`` (always empty for pairwise rules)."""
    _check_rule(rule)
    if rule == "exhaustive":
        raise ValueError("'exhaustive' has no incremental form; call exhaustive_merge")
    if cap < 1:
        raise ValueError("per-class cap must be >= 1")
    groups = [[o] for o in cm.canonical_order()]
    cur = cm.canonical()
    dropped: list = []
    while cur.R > cap:
        if rule == "drop_smallest":
            nxt, r, cnt = drop_smallest_step(cur)
            if events is not None:
                events.append(MergeEvent(cur.class_id, cnt, cnt, 0.0, component_bytes))
            dropped.extend(groups[r])
            groups = groups[:r]
            cur = nxt
            continue
        cost, i, j = select_pair(cur, rule, gen)
        if events is not None:
            events.append(MergeEvent(cur.class_id, cost, float(cur.counts[i]),
                                     float(cur.counts[j]), component_bytes))
        raw = _merge_pair_raw(cur, i, j, pooling)
        g_raw = [groups[r] for r in range(cur.R) if r not in (i, j)] + [groups[i] + groups[j]]
        groups = [g_raw[o] for o in raw.canonical_order()]
        cur = raw.canonical()
    return cur, groups, dropped


def _set_partitions(R: int, m: int):
    """All partitions of range(R) into exactly m non-empty blocks (restricted-growth order)."""
    a = [0] * R

    def rec(pos, used):
        if R - pos < m - used:
            return
        if pos == R:
            yield list(a)
            return
        for b in range(min(used + 1, m)):
            a[pos] = b
            yield from rec(pos + 1, max(used, b + 1))

    yield from rec(0, 0)


def _subset_stats(cm: ClassMixture):
    """Exact pooled (N, mean, var) and Delta-objective J for every non-empty subset (bitmask)."""
    R = cm.R
    n, mu, v = cm.counts, cm.means, cm.variances
    S = 1 << R
    N = torch.zeros(S, dtype=torch.float64)
    M = torch.zeros(S, cm.d, dtype=torch.float64)
    V = torch.zeros(S, cm.d, dtype=torch.float64)
    J = torch.zeros(S, dtype=torch.float64)
    for mask in range(1, S):
        idx = torch.tensor([r for r in range(R) if mask >> r & 1], dtype=torch.long)
        ni = n[idx]
        tot = ni.sum()
        mean = (ni[:, None] * mu[idx]).sum(0) / tot
        var = (ni[:, None] * (v[idx] + (mu[idx] - mean) ** 2)).sum(0) / tot
        N[mask], M[mask], V[mask] = tot, mean, var
        w2 = ((mu[idx] - mean) ** 2).sum(1) + ((v[idx].sqrt() - var.sqrt()) ** 2).sum(1)
        J[mask] = (ni * w2).sum()
    return N, M, V, J


def partition_cost_j(cm: ClassMixture, groups) -> float:
    """Delta lifted to a partition: J = sum_G sum_{i in G} n_i W2^2(i, pooled(G))."""
    tot = 0.0
    for g in groups:
        idx = torch.tensor(sorted(g), dtype=torch.long)
        ni = cm.counts[idx]
        mean = (ni[:, None] * cm.means[idx]).sum(0) / ni.sum()
        var = (ni[:, None] * (cm.variances[idx] + (cm.means[idx] - mean) ** 2)).sum(0) / ni.sum()
        w2 = ((cm.means[idx] - mean) ** 2).sum(1) + ((cm.variances[idx].sqrt() - var.sqrt()) ** 2).sum(1)
        tot += float((ni * w2).sum())
    return tot


def pool_groups(cm: ClassMixture, groups, pooling: str = "moment") -> ClassMixture:
    """Moment-pool each group of input indices (sequential pool_two in index order)."""
    n, mu, v = [], [], []
    fn = pool_two if pooling == "moment" else barycenter_two
    for g in groups:
        g = sorted(g)
        a = (cm.counts[g[0]], cm.means[g[0]], cm.variances[g[0]])
        for r in g[1:]:
            a = fn(*a, cm.counts[r], cm.means[r], cm.variances[r])
        n.append(a[0].reshape(1)), mu.append(a[1][None]), v.append(a[2][None])
    return ClassMixture(cm.class_id, torch.cat(n), torch.cat(mu), torch.cat(v)).canonical()


def subset_log_density(cm: ClassMixture, stats, X: torch.Tensor, floor: float) -> torch.Tensor:
    """L[S, x] = log(N_S / N_tot) + log Normal(x | M_S, diag max(V_S, floor)) for every non-empty
    subset S (bitmask) of the components of ``cm``: the density of the moment-pooled group S as a
    mixture component. Any partition's log q(x) is logsumexp of L over its groups' masks."""
    N, M, V, _ = stats
    R = cm.R
    Vf = V.clamp_min(floor)
    L = torch.empty(1 << R, X.shape[0], dtype=torch.float64)
    L[0] = -float("inf")
    logw = (N / N[(1 << R) - 1]).clamp_min(1e-300).log()
    for mask in range(1, 1 << R):
        z = (X - M[mask]) ** 2 / Vf[mask]
        L[mask] = logw[mask] - 0.5 * (cm.d * LOG_2PI + Vf[mask].log().sum() + z.sum(1))
    return L


def exhaustive_merge(cm: ClassMixture, m: int, objective: str = "j", samples=None,
                     var_floor: Optional[float] = None, max_chunk_elems: int = 20_000_000,
                     cache: Optional[dict] = None):
    """OFFLINE ONLY. Best partition of the R components into exactly m groups.

    objective="j":  minimise J (Delta's objective lifted to partitions).
    objective="kl": minimise the Monte-Carlo KL(p||q) estimate on ``samples`` = (X [N,d], logp [N])
                    drawn from p; log densities use floored variances (``var_floor``, default
                    class_var_floor(p)). The SAME samples must be used to score other rules.
    ``cache`` (optional dict) keeps the subset statistics / density table across calls on the SAME
    mixture, samples and floor (it only saves time; results are identical).
    Groups (of INPUT indices) are moment-pooled with pool_two. Ties go to the first partition in
    restricted-growth order over the canonical component order.
    Returns (mixture, groups, info)."""
    order0 = cm.canonical_order()
    cm = cm.canonical()
    R = cm.R
    if R > EXHAUSTIVE_MAX_R:
        raise ValueError(f"exhaustive merge refuses R={R} > {EXHAUSTIVE_MAX_R}")
    if not 1 <= m <= R:
        raise ValueError(f"need 1 <= m <= R, got m={m}, R={R}")
    if objective not in ("j", "kl"):
        raise ValueError("objective must be 'j' or 'kl'")
    if cache is not None and "stats" in cache:
        stats = cache["stats"]
    else:
        stats = _subset_stats(cm)
        if cache is not None:
            cache["stats"] = stats
    N, M, V, J = stats
    parts = list(_set_partitions(R, m))
    masks = torch.zeros(len(parts), m, dtype=torch.long)
    for p_i, a in enumerate(parts):
        for r, b in enumerate(a):
            masks[p_i, b] |= 1 << r
    if objective == "j":
        score = J[masks].sum(1)
    else:
        if samples is None:
            raise ValueError("objective='kl' needs samples=(X, logp)")
        X, logp = samples
        fl = class_var_floor(cm) if var_floor is None else float(var_floor)
        if cache is not None and "L" in cache:  # caller guarantees the same samples / floor
            L = cache["L"]
        else:
            L = subset_log_density(cm, stats, X, fl)
            if cache is not None:
                cache["L"] = L
        chunk = max(1, max_chunk_elems // (m * X.shape[0]))
        score = torch.empty(len(parts), dtype=torch.float64)
        for s in range(0, len(parts), chunk):
            score[s:s + chunk] = -torch.logsumexp(L[masks[s:s + chunk]], dim=1).mean(1)
        score = score + float(logp.mean())  # KL estimate
    best = int(torch.argmin(score))
    a = parts[best]
    groups_c = [[r for r in range(R) if a[r] == b] for b in range(m)]  # canonical indices
    out = pool_groups(cm, groups_c)
    groups = [[order0[r] for r in g] for g in groups_c]               # input indices
    info = {"objective": objective, "n_partitions": len(parts), "score": float(score[best]),
            "J": float(J[masks[best]].sum())}
    return out, groups, info


def greedy_merge_to_cap(cm: ClassMixture, cap: Optional[int], events=None,
                        component_bytes: int = 0, rule: str = "moment", *,
                        select: str = "delta_greedy",
                        gen: Optional[torch.Generator] = None) -> ClassMixture:
    """``rule`` is the POOLING rule (moment|barycenter, pre-existing); ``select`` is the new
    component-selection rule (see SELECT_RULES). ``compress_classes`` exposes it as ``rule=``."""
    _check_pooling(rule, "rule")
    _check_rule(select)
    if select == "exhaustive":
        if cap is None:
            return cm.canonical()
        if cm.R <= cap:
            return cm.canonical()
        return exhaustive_merge(cm, cap, "j")[0]  # J objective; KL variant: call exhaustive_merge
    if select != "delta_greedy":
        if cap is None:
            return cm.canonical()
        return merge_to_cap_traced(cm, cap, select, gen, rule, events, component_bytes)[0]
    cm = cm.canonical()
    if cap is None:
        return cm
    if cap < 1:
        raise ValueError("per-class cap must be >= 1")
    while cm.R > cap:
        cost, i, j = best_pair(cm)
        if events is not None:
            events.append(MergeEvent(cm.class_id, cost, float(cm.counts[i]),
                                     float(cm.counts[j]), component_bytes))
        cm = merge_pair(cm, i, j, rule)
    return cm


def compress_classes(
    classes: Dict[int, ClassMixture],
    per_class_cap: Optional[int] = None,
    budget_bytes: Optional[int] = None,
    nbytes_fn: Optional[Callable[[Dict[int, ClassMixture]], int]] = None,
    component_bytes: int = 0,
    merge_rule: str = "moment",
    rule: str = "delta_greedy",
    gen: Optional[torch.Generator] = None,
):
    """Enforce a per-class component cap, then a total serialized-byte budget.

    ``merge_rule`` is the pooling rule (moment|barycenter); ``rule`` selects WHICH components to
    merge (SELECT_RULES; 'exhaustive' is offline only). ``rule='delta_greedy'`` is the original
    behaviour below, unchanged. Other rules choose the next class with their own criterion:
    kl_greedy: smallest B per byte; random: a uniformly random class with >= 2 components
    (``gen`` required); drop_smallest: the class holding the globally smallest count.

    Under a budget, repeatedly merge the feasible same-class pair with the
    smallest merge-cost increase per byte saved (ties: class id, then canonical
    pair index) until the packet fits.  At least one component per represented
    class is always kept; if even that does not fit, ``status='infeasible'`` is
    returned with the one-component-per-class packet (classes are never
    silently dropped).
    """
    _check_pooling(merge_rule, "merge_rule")
    _check_rule(rule)
    if rule == "exhaustive":
        raise ValueError("'exhaustive' is offline only; it is not a compress_classes rule")
    if rule == "random" and gen is None:
        raise ValueError("rule 'random' needs a seeded torch.Generator (gen=...)")
    report = CompressionReport(per_class_cap=per_class_cap, budget_bytes=budget_bytes)
    report.components_before = sum(cm.R for cm in classes.values())
    if nbytes_fn is not None:
        report.bytes_before = nbytes_fn(classes)
    out = {c: greedy_merge_to_cap(cm, per_class_cap, report.events, component_bytes, merge_rule,
                                  select=rule, gen=gen)
           for c, cm in sorted(classes.items())}
    if budget_bytes is not None and rule != "delta_greedy":
        if nbytes_fn is None or component_bytes <= 0:
            raise ValueError("a byte budget needs nbytes_fn and component_bytes")
        cand = {c: kl_best_pair(cm) for c, cm in out.items()} if rule == "kl_greedy" else None
        while nbytes_fn(out) > budget_bytes:
            eligible = [c for c in sorted(out) if out[c].R >= 2]
            if not eligible:
                report.status = "infeasible"
                break
            if rule == "kl_greedy":
                key = min((cand[c][0] / component_bytes, c, cand[c][1], cand[c][2]) for c in eligible)
                _, c, i, j = key
                cost = cand[c][0]
            elif rule == "random":
                c = eligible[int(torch.randint(len(eligible), (1,), generator=gen))]
                cost, i, j = random_pair(out[c], gen)
            else:  # drop_smallest: class owning the globally smallest component count
                c = min((float(out[c].counts[-1]), c) for c in eligible)[1]
                i = j = None
            cm = out[c]
            if rule == "drop_smallest":
                nxt, _, cnt = drop_smallest_step(cm)
                report.events.append(MergeEvent(c, cnt, cnt, 0.0, component_bytes))
                out[c] = nxt
            else:
                report.events.append(MergeEvent(c, cost, float(cm.counts[i]),
                                                float(cm.counts[j]), component_bytes))
                out[c] = merge_pair(cm, i, j, merge_rule)
                if cand is not None:
                    cand[c] = kl_best_pair(out[c])
    elif budget_bytes is not None:
        if nbytes_fn is None or component_bytes <= 0:
            raise ValueError("a byte budget needs nbytes_fn and component_bytes")
        # Cache the best pair per class; only the merged class changes per step.
        cand = {c: best_pair(cm) for c, cm in out.items()}
        while nbytes_fn(out) > budget_bytes:
            choice = None
            for c, bp in cand.items():
                if bp is None:
                    continue
                key = (bp[0] / component_bytes, c, bp[1], bp[2])
                if choice is None or key < choice:
                    choice = key
            if choice is None:
                report.status = "infeasible"
                break
            _, c, i, j = choice
            cm = out[c]
            report.events.append(MergeEvent(c, cand[c][0], float(cm.counts[i]),
                                            float(cm.counts[j]), component_bytes))
            out[c] = merge_pair(cm, i, j, merge_rule)
            cand[c] = best_pair(out[c])
    report.components_after = sum(cm.R for cm in out.values())
    if nbytes_fn is not None:
        report.bytes_after = nbytes_fn(out)
    return out, report


def collapse_baseline_average(per_source: List[ClassMixture]) -> ClassMixture:
    """Reproduce the ORIGINAL H-SFP ``aggregation_mode=average`` rule.

    Unweighted mean of source means and unweighted mean of source variances.
    This ignores support counts and the between-source spread of the means, so
    it is NOT moment preserving. Kept only for the K=1 regression comparison.
    Each source must contribute exactly one component.
    """
    for m in per_source:
        if m.R != 1:
            raise ValueError("baseline_average pooling is defined for one component per source")
    stacked = concat_mixtures(per_source)
    return ClassMixture(stacked.class_id, stacked.counts.sum().reshape(1),
                        stacked.means.mean(0, keepdim=True),
                        stacked.variances.mean(0, keepdim=True))
