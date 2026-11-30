"""Mathematical correctness tests for MiSFP (misfp/)."""

import importlib.util
import io
import os
import sys
import unittest

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from misfp import (ClassMixture, FeatureSpace, FeatureSpaceMismatch, FitConfig, MixturePacket,
                   MixtureTransport, collapse_baseline_average, component_nbytes, compress_classes,
                   deserialize_packet, fit_class_mixture, get_misfp_config, make_generator,
                   merge_pair, mixture_log_prob, packet_nbytes, pool_packets, pool_two,
                   sample_mixture, serialize_packet, synthesize, transmit)
from misfp.merge import exhaustive_merge, greedy_merge_to_cap, pool_groups
from misfp.packets import CLASS_OVERHEAD_BYTES

D = torch.float64


def _moments(X):
    return X.shape[0], X.mean(0), X.var(0, unbiased=False)


def _cm_from_data(c, chunks):
    stats = [_moments(x) for x in chunks]
    return ClassMixture(c, torch.tensor([float(s[0]) for s in stats]),
                        torch.stack([s[1] for s in stats]), torch.stack([s[2] for s in stats]))


def _space(dim, boundary="client_to_edge", sid="client_to_edge/local"):
    return FeatureSpace(boundary, dim, (dim,), sid)


class MomentPreservation(unittest.TestCase):
    def test_pool_two_matches_concatenated_data(self):
        g = torch.Generator().manual_seed(0)
        a = torch.randn(37, 5, generator=g, dtype=D) * 2 + 1
        b = torch.randn(11, 5, generator=g, dtype=D) * 0.3 - 4
        n, mu, v = pool_two(*_moments(a), *_moments(b))
        n_ref, mu_ref, v_ref = _moments(torch.cat([a, b]))
        self.assertEqual(n, n_ref)
        torch.testing.assert_close(mu, mu_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(v, v_ref, rtol=1e-12, atol=1e-12)

    def test_any_merge_sequence_preserves_count_mean_second_moment(self):
        g = torch.Generator().manual_seed(1)
        chunks = [torch.randn(int(n), 4, generator=g, dtype=D) + 3 * k
                  for k, n in enumerate([5, 9, 3, 20, 7, 1])]
        cm = _cm_from_data(7, chunks)
        n_ref, mu_ref, v_ref = _moments(torch.cat(chunks))
        for cap in (5, 3, 2, 1):
            out = greedy_merge_to_cap(cm, cap)
            self.assertEqual(out.R, cap)
            self.assertAlmostEqual(out.total, n_ref, places=10)
            torch.testing.assert_close(out.mixture_mean(), mu_ref, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(out.mixture_variance(), v_ref, rtol=1e-11, atol=1e-11)
        one = greedy_merge_to_cap(cm, 1)
        torch.testing.assert_close(one.means[0], mu_ref, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(one.variances[0], v_ref, rtol=1e-11, atol=1e-11)

    def test_collapse_equals_cap_one(self):
        g = torch.Generator().manual_seed(2)
        cm = _cm_from_data(0, [torch.randn(6, 3, generator=g, dtype=D) + i for i in range(4)])
        a, b = cm.collapse(), greedy_merge_to_cap(cm, 1)
        torch.testing.assert_close(a.means, b.means)
        torch.testing.assert_close(a.variances, b.variances)

    def test_streamed_fit_moments_equal_direct_cluster_moments(self):
        g = torch.Generator().manual_seed(3)
        X = torch.cat([torch.randn(40, 3, generator=g, dtype=D) - 5,
                       torch.randn(60, 3, generator=g, dtype=D) + 5])
        cfg = FitConfig(k=2, chunk_size=7)  # force multi-chunk streaming
        cm, info = fit_class_mixture(X, 3, cfg, make_generator(0))
        self.assertEqual(cm.R, 2)
        left = X[:40]  # the negative mode
        idx = int(cm.means[:, 0].argmin())
        torch.testing.assert_close(cm.means[idx], left.mean(0), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(cm.variances[idx], left.var(0, unbiased=False),
                                   rtol=1e-10, atol=1e-12)
        self.assertEqual(sorted(cm.counts.tolist()), [40.0, 60.0])


class Sampling(unittest.TestCase):
    def test_component_proportions_and_moments(self):
        cm = ClassMixture(0, torch.tensor([1.0, 3.0]),
                          torch.tensor([[-2.0, 0.0], [2.0, 1.0]], dtype=D),
                          torch.tensor([[0.01, 0.04], [0.09, 0.25]], dtype=D))
        n = 200_000
        Z, comp = sample_mixture(cm, n, make_generator("s", 1))
        frac = (comp == 1).double().mean().item()
        se = (0.75 * 0.25 / n) ** 0.5
        self.assertLess(abs(frac - 0.75), 5 * se)
        torch.testing.assert_close(Z.mean(0), cm.mixture_mean(), rtol=0, atol=0.01)
        torch.testing.assert_close(Z.var(0, unbiased=False), cm.mixture_variance(), rtol=0.02, atol=0.01)
        for r in range(2):
            Zr = Z[comp == r]
            torch.testing.assert_close(Zr.mean(0), cm.means[r], rtol=0, atol=0.01)
            torch.testing.assert_close(Zr.var(0, unbiased=False), cm.variances[r], rtol=0.03, atol=1e-3)

    def test_synthesize_balanced_class_prior_and_labels(self):
        classes = {3: ClassMixture(3, torch.tensor([1.0]), torch.zeros(1, 2, dtype=D), torch.ones(1, 2, dtype=D)),
                   9: ClassMixture(9, torch.tensor([5.0, 5.0]), torch.ones(2, 2, dtype=D), torch.ones(2, 2, dtype=D))}
        X, y, comp = synthesize(classes, 7, make_generator(1), feature_shape=(2, 1, 1))
        self.assertEqual(tuple(X.shape), (14, 2, 1, 1))
        self.assertEqual(y.tolist(), [3] * 7 + [9] * 7)
        self.assertEqual(X.dtype, torch.float32)

    def test_seeded_sampling_is_reproducible(self):
        cm = ClassMixture(0, torch.tensor([1.0, 2.0]), torch.randn(2, 3, dtype=D), torch.ones(2, 3, dtype=D))
        a = sample_mixture(cm, 50, make_generator("x", 3))[0]
        b = sample_mixture(cm, 50, make_generator("x", 3))[0]
        self.assertTrue(torch.equal(a, b))


class DegenerateInputs(unittest.TestCase):
    def test_absent_class_and_nonfinite_rows(self):
        cfg = FitConfig(k=2)
        cm, info = fit_class_mixture(torch.full((3, 4), float("nan")), 1, cfg, make_generator(0))
        self.assertIsNone(cm)
        self.assertEqual(info["fallback"], "absent")
        X = torch.randn(10, 4, dtype=D)
        X[2, 1] = float("inf")
        cm, info = fit_class_mixture(X, 1, cfg, make_generator(0))
        self.assertEqual(info["dropped_nonfinite"], 1)
        self.assertAlmostEqual(cm.total, 9.0)

    def test_singleton_and_tiny_classes_fall_back_to_k1(self):
        cfg = FitConfig(k=4, min_component_support=3)
        cm, info = fit_class_mixture(torch.ones(1, 5, dtype=D), 0, cfg, make_generator(0))
        self.assertEqual(cm.R, 1)
        self.assertTrue(torch.equal(cm.variances, torch.zeros(1, 5, dtype=D)))
        self.assertEqual(info["fallback"], "insufficient_support")
        cm, info = fit_class_mixture(torch.randn(5, 2, dtype=D), 0, cfg, make_generator(0))
        self.assertEqual(cm.R, 1)  # 5 // 3 = 1

    def test_duplicate_features_limit_k(self):
        X = torch.cat([torch.zeros(10, 3, dtype=D), torch.ones(10, 3, dtype=D)])
        cm, info = fit_class_mixture(X, 0, FitConfig(k=4, min_component_support=2), make_generator(0))
        self.assertEqual(cm.R, 2)  # only two distinct rows
        self.assertTrue(torch.equal(cm.variances, torch.zeros(2, 3, dtype=D)))

    def test_min_support_enforced_for_every_component(self):
        g = torch.Generator().manual_seed(4)
        X = torch.cat([torch.randn(30, 2, generator=g, dtype=D), torch.tensor([[50.0, 50.0]], dtype=D)])
        cm, _ = fit_class_mixture(X, 0, FitConfig(k=3, min_component_support=3), make_generator(0))
        self.assertTrue((cm.counts >= 3).all())

    def test_variance_floor_only_at_evaluation_and_sampling(self):
        cm = ClassMixture(0, torch.tensor([4.0]), torch.zeros(1, 2, dtype=D), torch.zeros(1, 2, dtype=D))
        self.assertTrue(torch.equal(cm.variances, torch.zeros(1, 2, dtype=D)))  # stored unfloored
        lp = mixture_log_prob(torch.zeros(1, 2, dtype=D), cm, 1e-6)
        self.assertTrue(torch.isfinite(lp).all())
        Z, _ = sample_mixture(cm, 10, make_generator(0), var_floor=1e-4)
        self.assertGreater(float(Z.std()), 0)
        merged = merge_pair(ClassMixture(0, torch.tensor([1.0, 1.0]), torch.tensor([[0.0], [2.0]], dtype=D),
                                         torch.zeros(2, 1, dtype=D)), 0, 1)
        self.assertAlmostEqual(float(merged.variances[0, 0]), 1.0)  # exact, no floor leakage

    def test_invalid_mixtures_rejected(self):
        with self.assertRaises(ValueError):
            ClassMixture(0, torch.tensor([1.0]), torch.tensor([[float("nan")]], dtype=D), torch.ones(1, 1, dtype=D))
        with self.assertRaises(ValueError):
            ClassMixture(0, torch.tensor([0.0]), torch.zeros(1, 1, dtype=D), torch.ones(1, 1, dtype=D))
        with self.assertRaises(ValueError):
            ClassMixture(0, torch.tensor([1.0]), torch.zeros(1, 1, dtype=D), -torch.ones(1, 1, dtype=D))


class Budgets(unittest.TestCase):
    def _classes(self, Rs, d=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {c: ClassMixture(c, torch.rand(R, generator=g, dtype=D) + 1,
                                torch.randn(R, d, generator=g, dtype=D) * (c + 1),
                                torch.rand(R, d, generator=g, dtype=D))
                for c, R in Rs.items()}

    def _nbytes_fn(self, d, prec="float32", header=10):
        per = component_nbytes(d, prec)
        return (lambda cl: 8 + header + sum(CLASS_OVERHEAD_BYTES + cm.R * per for cm in cl.values())), per

    def test_budget_enforced_and_classes_kept(self):
        classes = self._classes({0: 4, 1: 3, 2: 1})
        fn, per = self._nbytes_fn(4)
        budget = fn(classes) - 3 * per
        out, rep = compress_classes(classes, None, budget, fn, per)
        self.assertEqual(rep.status, "ok")
        self.assertLessEqual(fn(out), budget)
        self.assertEqual(sorted(out), [0, 1, 2])
        self.assertEqual(rep.components_after, 5)

    def test_infeasible_budget_reported_not_dropped(self):
        classes = self._classes({0: 3, 1: 2})
        fn, per = self._nbytes_fn(4)
        out, rep = compress_classes(classes, None, 10, fn, per)
        self.assertEqual(rep.status, "infeasible")
        self.assertEqual(sorted(out), [0, 1])
        self.assertTrue(all(cm.R == 1 for cm in out.values()))

    def test_global_budget_merges_cheapest_pair_first(self):
        far = ClassMixture(0, torch.tensor([10.0, 10.0]), torch.tensor([[-5.0], [5.0]], dtype=D), torch.ones(2, 1, dtype=D))
        near = ClassMixture(1, torch.tensor([10.0, 10.0]), torch.tensor([[0.0], [0.1]], dtype=D), torch.ones(2, 1, dtype=D))
        fn, per = self._nbytes_fn(1)
        out, rep = compress_classes({0: far, 1: near}, None, fn({0: far, 1: near}) - per, fn, per)
        self.assertEqual(out[0].R, 2)
        self.assertEqual(out[1].R, 1)

    def test_deterministic_tie_breaking(self):
        # Two identical classes: a tie between classes resolves to the lower class id.
        cm = ClassMixture(0, torch.tensor([1.0, 1.0]), torch.tensor([[0.0], [1.0]], dtype=D), torch.ones(2, 1, dtype=D))
        cm1 = ClassMixture(1, cm.counts, cm.means, cm.variances)
        fn, per = self._nbytes_fn(1)
        for _ in range(3):
            out, _ = compress_classes({1: cm1, 0: cm}, None, fn({0: cm, 1: cm1}) - per, fn, per)
            self.assertEqual((out[0].R, out[1].R), (1, 2))

    def test_permutation_and_component_id_invariance(self):
        cm = self._classes({0: 6})[0]
        perm = torch.tensor([3, 0, 5, 1, 4, 2])
        shuffled = ClassMixture(0, cm.counts[perm], cm.means[perm], cm.variances[perm],
                                torch.tensor([90, 17, 4, 55, 3, 8]))
        for cap in (4, 2, 1):
            a, b = greedy_merge_to_cap(cm, cap), greedy_merge_to_cap(shuffled, cap)
            torch.testing.assert_close(a.counts, b.counts)
            torch.testing.assert_close(a.means, b.means)
            torch.testing.assert_close(a.variances, b.variances)


class SerializationAndCompat(unittest.TestCase):
    def _packet(self, prec="float32", d=6):
        g = torch.Generator().manual_seed(5)
        classes = {c: ClassMixture(c, torch.tensor([3.0, 1.5])[: R], torch.randn(R, d, generator=g, dtype=D),
                                   torch.rand(R, d, generator=g, dtype=D))
                   for c, R in ((0, 2), (4, 1))}
        return MixturePacket(_space(d), "client_7", 3, classes, prec)

    def test_roundtrip_and_exact_byte_count(self):
        for prec in ("float32", "float16"):
            p = self._packet(prec)
            blob = serialize_packet(p)
            self.assertEqual(len(blob), packet_nbytes(p))
            q = deserialize_packet(blob)
            self.assertEqual(q.space, p.space)
            self.assertEqual(sorted(q.classes), [0, 4])
            tol = 1e-6 if prec == "float32" else 2e-3
            for c in p.classes:
                torch.testing.assert_close(q.classes[c].means, p.classes[c].means, rtol=tol, atol=tol)
                torch.testing.assert_close(q.classes[c].counts, p.classes[c].counts)
            # the transmitted (dequantized) packet re-serializes bit-identically
            self.assertEqual(serialize_packet(q), blob)

    def test_fp16_halves_moment_bytes(self):
        self.assertEqual(component_nbytes(128, "float32") - 8, 2 * (component_nbytes(128, "float16") - 8))

    def test_transport_accounting_equals_serialized_bytes(self):
        rx, n = transmit(self._packet())
        t = MixtureTransport(rx, n)
        self.assertLess(t.tensor_nbytes(), n)
        protos, stds = t
        self.assertEqual(tuple(protos[0].shape), (2, 6))
        torch.testing.assert_close(stds[0].double() ** 2, rx.classes[0].variances, rtol=1e-6, atol=1e-7)

    def test_checkpoint_resume_reproducibility(self):
        """Packets + generator state saved mid-stream reproduce later synthesis exactly."""
        p, _ = transmit(self._packet())  # a node's state is the RECEIVED packet
        g = make_generator("resume", 1)
        synthesize(p.classes, 5, g)  # consume some stream
        buf = io.BytesIO()
        torch.save({"packet": serialize_packet(p), "gen": g.get_state()}, buf)
        expect = synthesize(p.classes, 9, g)[0]
        buf.seek(0)
        ck = torch.load(buf)
        g2 = torch.Generator()
        g2.set_state(ck["gen"])
        got = synthesize(deserialize_packet(ck["packet"]).classes, 9, g2)[0]
        self.assertTrue(torch.equal(expect, got))

    def test_incompatible_spaces_refused(self):
        a = self._packet()
        b = MixturePacket(_space(6, sid="client_to_edge/snapshot@r3"), "client_1", 3, a.classes)
        with self.assertRaises(FeatureSpaceMismatch):
            pool_packets([a, b])
        c = MixturePacket(_space(5), "client_2", 3,
                          {0: ClassMixture(0, torch.tensor([1.0]), torch.zeros(1, 5, dtype=D), torch.ones(1, 5, dtype=D))})
        with self.assertRaises(FeatureSpaceMismatch):
            pool_packets([a, c])
        with self.assertRaises(FeatureSpaceMismatch):
            MixturePacket(_space(5), "x", 0, a.classes)

    def test_pooling_keeps_all_same_class_components(self):
        a, b = self._packet(), self._packet()
        pooled = pool_packets([a, b])
        self.assertEqual(pooled[0].R, 4)
        self.assertEqual(pooled[4].R, 2)


def _load_hsfp_hierarchy():
    """Import H-SFP's hierarchy.py as a standalone module (no sys.path changes)."""
    sys.path.insert(0, os.path.join(ROOT, "classification", "H-SFP"))
    try:
        spec = importlib.util.spec_from_file_location(
            "_hsfp_hierarchy", os.path.join(ROOT, "classification", "H-SFP", "hierarchy.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


class BaselineAgreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = _load_hsfp_hierarchy()

    def test_k1_client_packet_equals_hsfp_mean_and_population_std(self):
        g = torch.Generator().manual_seed(6)
        X = torch.randn(40, 8, generator=g)
        y = torch.randint(0, 3, (40,), generator=g)
        protos, stds = self.h.calculate_prototypes_and_distribution(X, y)
        for c in protos:
            cm, _ = fit_class_mixture(X[y == c], c, FitConfig(k=1), make_generator(0))
            torch.testing.assert_close(cm.means[0].float(), protos[c], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(cm.variances[0].sqrt().float(), stds[c], rtol=1e-5, atol=1e-6)

    def test_baseline_average_pooling_reproduces_hsfp_aggregation(self):
        g = torch.Generator().manual_seed(7)
        outs, per_source = {}, {}
        for s, n in enumerate([3, 10, 25]):
            X = torch.randn(n, 4, generator=g) + s
            mu, sd = X.mean(0), X.std(0, unbiased=False)
            outs[s] = ({0: mu}, {0: sd})
            per_source[s] = ClassMixture(0, torch.tensor([float(n)]), mu[None].double(), (sd ** 2)[None].double())
        # H-SFP aggregation_mode="average" (hierarchy.py / ehsfp.aggregation):
        ref_mu = torch.stack([outs[s][0][0] for s in outs]).mean(0)
        ref_sd = torch.sqrt(torch.stack([outs[s][1][0] ** 2 for s in outs]).mean(0))
        got = collapse_baseline_average(list(per_source.values()))
        torch.testing.assert_close(got.means[0].float(), ref_mu, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(got.variances[0].sqrt().float(), ref_sd, rtol=1e-6, atol=1e-6)
        # ...and it differs from exact moment pooling whenever sources disagree,
        # which is the documented H-SFP vs MiSFP-K1 difference.
        exact = greedy_merge_to_cap(ClassMixture(0, torch.cat([m.counts for m in per_source.values()]),
                                                 torch.cat([m.means for m in per_source.values()]),
                                                 torch.cat([m.variances for m in per_source.values()])), 1)
        self.assertGreater(float((exact.variances - got.variances).abs().max()), 1e-3)


class ConfigResolution(unittest.TestCase):
    def test_variants_and_ehsfp_guard(self):
        self.assertEqual(get_misfp_config({"misfp_variant": "k2"})["misfp_local_k"], 2)
        self.assertEqual(get_misfp_config({"misfp_variant": "adaptive"})["misfp_local_k_mode"], "adaptive")
        self.assertEqual(get_misfp_config({"misfp_variant": "edge"})["misfp_edge_out_cap"], 4)
        with self.assertRaises(ValueError):
            get_misfp_config({"misfp_variant": "k2"}, {"use_episodic_memory": True})
        with self.assertRaises(ValueError):
            get_misfp_config({"misfp_variant": "k2", "misfp_pooling": "baseline_average"})
        with self.assertRaises(ValueError):
            get_misfp_config({"misfp_variant": "mc-hsfp"})
        cfg = get_misfp_config({"misfp_variant": "k2", "misfp_client_budget": "match_k1_fp32:1.5"})
        self.assertEqual(cfg["_client_budget"], ("match_k1_fp32", 1.5))


class AdaptiveSelection(unittest.TestCase):
    def test_bimodal_selects_two_unimodal_selects_one(self):
        g = torch.Generator().manual_seed(8)
        bi = torch.cat([torch.randn(60, 2, generator=g, dtype=D) * 0.1 - 2,
                        torch.randn(60, 2, generator=g, dtype=D) * 0.1 + 2])
        uni = torch.randn(120, 2, generator=g, dtype=D)
        cfg = FitConfig(k_mode="adaptive", k=4)
        cm_bi, info_bi = fit_class_mixture(bi, 0, cfg, make_generator(1))
        cm_uni, info_uni = fit_class_mixture(uni, 0, cfg, make_generator(1))
        self.assertGreaterEqual(cm_bi.R, 2)
        self.assertEqual(cm_uni.R, 1)
        self.assertIsNotNone(info_bi["nll_val"])

    def test_insufficient_validation_support_falls_back(self):
        cm, info = fit_class_mixture(torch.randn(6, 2, dtype=D), 0, FitConfig(k_mode="adaptive", k=4),
                                     make_generator(0))
        self.assertEqual(cm.R, 1)
        self.assertEqual(info["fallback"], "insufficient_validation_support")


GOLDEN_DELTA_DIGEST = "e59c4e8f5708e3efc3395c8f33b56bc876dcd85b1f57a1b7c0b1ff511f784d5a"


def _legacy_greedy_merge_to_cap(cm, cap, events=None, component_bytes=0, rule="moment"):
    """Verbatim copy of greedy_merge_to_cap at git rev dfe4ca2 (before the merge-rule ablation)."""
    from misfp.merge import MergeEvent, best_pair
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


def _blobs(R, d, seed, n_lo=2, n_hi=60):
    g = torch.Generator().manual_seed(seed)
    n = torch.randint(n_lo, n_hi, (R,), generator=g).double()
    mu = torch.randn(R, d, generator=g, dtype=D) * 2
    v = torch.rand(R, d, generator=g, dtype=D) + 0.05
    return ClassMixture(0, n, mu, v)


def _bytes_of(classes, d):
    pk = MixturePacket(FeatureSpace("client_to_edge", d, (d,), "client_to_edge/local"),
                       "src", 1, classes, "float32")
    return serialize_packet(pk)


def _permuted(cm, seed):
    perm = torch.randperm(cm.R, generator=torch.Generator().manual_seed(seed))
    return ClassMixture(cm.class_id, cm.counts[perm], cm.means[perm], cm.variances[perm], perm.clone())


class MergeRuleAblation(unittest.TestCase):
    RULES = ("delta_greedy", "kl_greedy", "random")

    def test_delta_greedy_default_matches_pre_ablation_code_byte_for_byte(self):
        sys.path.insert(0, os.path.dirname(__file__))
        import _golden_delta_fixtures as gf
        self.assertEqual(gf.digest_all(), GOLDEN_DELTA_DIGEST)  # default arguments
        self.assertEqual(
            gf.digest_all(
                compress=lambda *a, **k: compress_classes(*a, rule="delta_greedy", **k),
                cap_fn=lambda cm, cap: greedy_merge_to_cap(cm, cap, select="delta_greedy")),
            GOLDEN_DELTA_DIGEST)
        # the name clash is guarded: a selection rule can no longer silently become a pooling rule
        with self.assertRaises(ValueError):
            greedy_merge_to_cap(_blobs(4, 2, 0), 2, rule="delta_greedy")

    def test_delta_greedy_equals_verbatim_legacy_loop(self):
        for seed in range(6):
            cm = _blobs(3 + seed, 4, seed)
            for cap in (None, 5, 2, 1):
                ev_new, ev_old = [], []
                a = greedy_merge_to_cap(cm, cap, ev_new, 7, select="delta_greedy")
                b = _legacy_greedy_merge_to_cap(cm, cap, ev_old, 7)
                self.assertEqual(_bytes_of({0: a}, 4), _bytes_of({0: b}, 4))
                self.assertEqual([(e.cost, e.n_a, e.n_b) for e in ev_new],
                                 [(e.cost, e.n_a, e.n_b) for e in ev_old])

    def test_pairwise_rules_preserve_count_mean_second_moment(self):
        from misfp.merge import RULE_PRESERVES_MOMENTS
        cm = _blobs(9, 5, 3)
        n0, mu0, v0 = cm.total, cm.mixture_mean(), cm.mixture_variance()
        s0 = v0 + mu0 ** 2
        for rule in self.RULES:
            self.assertTrue(RULE_PRESERVES_MOMENTS[rule])
            for cap in (6, 3, 2, 1):
                out = greedy_merge_to_cap(cm, cap, select=rule, gen=make_generator("t", rule, cap))
                self.assertEqual(out.R, cap)
                self.assertAlmostEqual(out.total / n0, 1.0, delta=1e-9)
                mu, v = out.mixture_mean(), out.mixture_variance()
                torch.testing.assert_close(mu, mu0, rtol=1e-9, atol=1e-12)
                torch.testing.assert_close(v + mu ** 2, s0, rtol=1e-9, atol=1e-12)

    def test_pairwise_rules_preserve_moments_under_byte_budget(self):
        d = 3
        classes = {c: _blobs(6, d, 20 + c) for c in range(4)}
        for c in classes:
            classes[c] = ClassMixture(c, classes[c].counts, classes[c].means, classes[c].variances)
        per = component_nbytes(d, "float32")
        nb = lambda cl: 100 + sum(CLASS_OVERHEAD_BYTES + cm.R * per for cm in cl.values())  # noqa: E731
        budget = nb(classes) - 9 * per
        for rule in self.RULES + ("drop_smallest",):
            out, rep = compress_classes(classes, None, budget, nb, per, rule=rule,
                                        gen=make_generator("b", rule))
            self.assertLessEqual(nb(out), budget)
            self.assertEqual(len(rep.events), 9)
            for c in classes:
                self.assertAlmostEqual(out[c].total / classes[c].total, 1.0, delta=1e-9)
                if rule != "drop_smallest":
                    torch.testing.assert_close(out[c].mixture_mean(), classes[c].mixture_mean(),
                                               rtol=1e-9, atol=1e-12)

    def test_drop_smallest_does_not_preserve_moments(self):
        from misfp.merge import RULE_PRESERVES_MOMENTS
        self.assertFalse(RULE_PRESERVES_MOMENTS["drop_smallest"])
        cm = _blobs(6, 3, 5)
        out = greedy_merge_to_cap(cm, 3, select="drop_smallest")
        self.assertEqual(out.R, 3)
        self.assertAlmostEqual(out.total / cm.total, 1.0, delta=1e-12)  # mass kept, shape changed
        self.assertGreater(float((out.mixture_mean() - cm.mixture_mean()).abs().max()), 1e-3)
        self.assertGreater(float((out.mixture_variance() - cm.mixture_variance()).abs().max()), 1e-3)
        # it kept exactly the three largest-count components (means untouched, counts rescaled)
        top = cm.canonical()
        torch.testing.assert_close(out.means, top.means[:3])
        torch.testing.assert_close(out.variances, top.variances[:3])
        torch.testing.assert_close(out.weights, top.counts[:3] / top.counts[:3].sum())

    def test_delta_and_kl_greedy_are_permutation_invariant_byte_identical(self):
        d = 4
        for rule in ("delta_greedy", "kl_greedy", "drop_smallest"):
            for seed in range(5):
                base = {c: _blobs(8, d, 100 * seed + c) for c in range(3)}
                base = {c: ClassMixture(c, m.counts, m.means, m.variances) for c, m in base.items()}
                ref = None
                for p in range(6):
                    cl = {c: _permuted(m, 1000 * p + c) for c, m in base.items()}
                    out, _ = compress_classes(cl, 3, rule=rule)
                    blob = _bytes_of(out, d)
                    ref = ref or blob
                    self.assertEqual(blob, ref, f"{rule} depends on component order")
                # also under a byte budget
                per = component_nbytes(d, "float32")
                nb = lambda cl: 100 + sum(CLASS_OVERHEAD_BYTES + m.R * per for m in cl.values())  # noqa: E731
                ref = None
                for p in range(4):
                    cl = {c: _permuted(m, 77 * p + c) for c, m in base.items()}
                    out, _ = compress_classes(cl, None, nb(base) - 7 * per, nb, per, rule=rule)
                    blob = _bytes_of(out, d)
                    ref = ref or blob
                    self.assertEqual(blob, ref, f"{rule} (budget) depends on component order")

    def test_exhaustive_j_is_permutation_invariant(self):
        cm = _blobs(6, 3, 9)
        outs = {_bytes_of({0: exhaustive_merge(_permuted(cm, s), 3, "j")[0]}, 3) for s in range(5)}
        self.assertEqual(len(outs), 1)

    def test_random_reproducible_for_fixed_seed_and_differs_across_seeds(self):
        cm = _blobs(8, 3, 4)
        outs = {}
        for seed in range(12):
            a = greedy_merge_to_cap(cm, 3, select="random", gen=make_generator("r", seed))
            b = greedy_merge_to_cap(cm, 3, select="random", gen=make_generator("r", seed))
            self.assertEqual(_bytes_of({0: a}, 3), _bytes_of({0: b}, 3))
            outs[seed] = _bytes_of({0: a}, 3)
        self.assertGreater(len(set(outs.values())), 1)
        with self.assertRaises(ValueError):
            greedy_merge_to_cap(cm, 3, select="random")  # a generator is mandatory

    def test_runnalls_bound_basics(self):
        from misfp.merge import class_var_floor, runnalls_costs
        cm = ClassMixture(0, torch.tensor([3.0, 3.0, 5.0]),
                          torch.tensor([[0.0, 0.0], [0.0, 0.0], [6.0, 0.0]], dtype=D),
                          torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=D))
        B = runnalls_costs(cm)
        self.assertAlmostEqual(float(B[0, 1]), 0.0, places=12)  # identical components
        self.assertGreater(float(B[0, 2]), 1.0)
        # hand value for B(0,2): pooled var dim0 = 1 + w0 w2 * 36 with w=(3/8, 5/8)
        v0 = 1 + (3 / 8) * (5 / 8) * 36
        import math
        want = 0.5 * 8 * math.log(v0)  # dim1 is unchanged (var 1 -> log 1 = 0); the singles log 1 = 0
        self.assertAlmostEqual(float(B[0, 2]), want, places=10)
        self.assertGreater(class_var_floor(cm), 0)

    def test_floor_constants_match_fit_defaults(self):
        from misfp.merge import VAR_ABS_FLOOR, VAR_REL_FLOOR
        cfg = FitConfig()
        self.assertEqual(VAR_REL_FLOOR, cfg.nll_rel_var_floor)
        self.assertEqual(VAR_ABS_FLOOR, cfg.nll_abs_var_floor)

    def test_traced_partition_agrees_with_cap_merge_and_tracks_membership(self):
        from misfp.merge import merge_to_cap_traced
        cm = _blobs(8, 3, 2)
        for rule in self.RULES:
            gen = lambda: make_generator("tr", rule)  # noqa: E731
            out, groups, dropped = merge_to_cap_traced(cm, 3, rule, gen())
            ref = greedy_merge_to_cap(cm, 3, select=rule, gen=gen())
            self.assertEqual(_bytes_of({0: out}, 3), _bytes_of({0: ref}, 3))
            self.assertEqual(sorted(i for g in groups for i in g), list(range(8)))
            self.assertEqual(dropped, [])
            torch.testing.assert_close(pool_groups(cm, groups).means, out.means, rtol=1e-9, atol=1e-12)

    def test_exhaustive_is_no_worse_than_greedy_and_guarded(self):
        from misfp.merge import merge_to_cap_traced, partition_cost_j
        for seed in range(4):
            cm = _blobs(7, 3, seed)
            _, g_delta, _ = merge_to_cap_traced(cm, 3, "delta_greedy")
            out, g_ex, info = exhaustive_merge(cm, 3, "j")
            self.assertLessEqual(partition_cost_j(cm, g_ex), partition_cost_j(cm, g_delta) + 1e-9)
            self.assertAlmostEqual(info["J"], partition_cost_j(cm, g_ex), places=8)
            self.assertEqual(info["n_partitions"], 301)  # Stirling S(7,3)
        with self.assertRaises(ValueError):
            exhaustive_merge(_blobs(11, 2, 0), 3, "j")
        with self.assertRaises(ValueError):
            compress_classes({0: _blobs(4, 2, 0)}, 2, rule="exhaustive")

    def test_exhaustive_kl_finds_the_mc_optimum_by_brute_force(self):
        from misfp.merge import _set_partitions, class_var_floor
        cm = _blobs(5, 2, 6).canonical()
        gen = make_generator("ex")
        X, _ = sample_mixture(cm, 3000, gen)
        fl = class_var_floor(cm)
        logp = mixture_log_prob(X, cm, fl)
        out, groups, info = exhaustive_merge(cm, 2, "kl", samples=(X, logp), var_floor=fl)
        best = None
        for a in _set_partitions(5, 2):
            gr = [[r for r in range(5) if a[r] == b] for b in range(2)]
            q = pool_groups(cm, gr)
            kl = float((logp - mixture_log_prob(X, q, fl)).mean())
            best = kl if best is None else min(best, kl)
        self.assertAlmostEqual(info["score"], best, places=8)


class MergeRuleConfigAndJournalIdentity(unittest.TestCase):
    JOURNAL_COMMIT = "ac91f76"  # journal_v1 code (identical misfp/ + MiSFP hierarchy to the recorded head 2c0a47ff)

    def test_config_semantics(self):
        base = get_misfp_config({"misfp_variant": "k4"})
        self.assertEqual(base["misfp_merge_rule"], "kl_greedy")      # the paper's method
        self.assertEqual(base["misfp_merge_pooling"], "moment")
        d = get_misfp_config({"misfp_variant": "k4", "misfp_merge_rule": "delta_greedy"})
        self.assertEqual((d["misfp_merge_rule"], d["misfp_merge_pooling"]), ("delta_greedy", "moment"))
        # legacy values keep their old meaning: pooling rule, with the old delta-greedy selection
        leg = get_misfp_config({"misfp_variant": "k4", "misfp_merge_rule": "barycenter"})
        self.assertEqual((leg["misfp_merge_rule"], leg["misfp_merge_pooling"]), ("delta_greedy", "barycenter"))
        for bad in ("exhaustive", "nonsense"):
            with self.assertRaises(ValueError):
                get_misfp_config({"misfp_variant": "k4", "misfp_merge_rule": bad})

    def _load_journal_package(self):
        import subprocess
        import tempfile
        tmp = tempfile.mkdtemp()
        repo = os.path.abspath(os.path.join(ROOT, ".."))
        try:
            subprocess.run(f"git -C '{repo}' archive {self.JOURNAL_COMMIT} Sources/misfp | tar -x -C '{tmp}'",
                           shell=True, check=True, capture_output=True)
        except Exception as e:  # pragma: no cover
            self.skipTest(f"cannot extract {self.JOURNAL_COMMIT}: {e}")
        os.rename(os.path.join(tmp, "Sources", "misfp"), os.path.join(tmp, "misfp_journal"))
        spec = importlib.util.spec_from_file_location(
            "misfp_journal", os.path.join(tmp, "misfp_journal", "__init__.py"),
            submodule_search_locations=[os.path.join(tmp, "misfp_journal")])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["misfp_journal"] = mod
        spec.loader.exec_module(mod)
        return mod

    def test_delta_greedy_packets_equal_journal_v1_code_byte_for_byte(self):
        old = self._load_journal_package()
        sys.path.insert(0, os.path.dirname(__file__))
        import _golden_delta_fixtures as gf
        n_cmp = 0
        for d, classes in gf.fixtures():
            per = component_nbytes(d, "float32")
            hlen = len(gf._packet(d, classes).header_bytes())

            def nbytes(cl, hlen=hlen, per=per):
                return 8 + hlen + sum(CLASS_OVERHEAD_BYTES + cm.R * per for cm in cl.values())

            old_classes = {c: old.ClassMixture(c, cm.counts, cm.means, cm.variances) for c, cm in classes.items()}
            full = nbytes(classes)
            cases = [(cap, None) for cap in (None, 4, 2, 1)] + [(None, int(f * full)) for f in (0.8, 0.5, 0.3)]
            for cap, budget in cases:
                for prec in ("float32", "float16"):
                    kw = dict(budget_bytes=budget, nbytes_fn=nbytes if budget else None, component_bytes=per if budget else 0)
                    new_out, _ = compress_classes(classes, cap, rule="delta_greedy", **kw)
                    old_out, _ = old.compress_classes(old_classes, cap, **kw)

                    def blob(mod, out):
                        pk = mod.MixturePacket(mod.FeatureSpace("client_to_edge", d, (d,), "client_to_edge/local"),
                                               "src", 1, out, prec)
                        return mod.serialize_packet(pk)
                    self.assertEqual(blob(sys.modules["misfp"], new_out), blob(old, old_out),
                                     f"delta_greedy differs from {self.JOURNAL_COMMIT} (cap={cap}, budget={budget}, {prec})")
                    n_cmp += 1
        self.assertGreater(n_cmp, 40)


if __name__ == "__main__":
    unittest.main()
