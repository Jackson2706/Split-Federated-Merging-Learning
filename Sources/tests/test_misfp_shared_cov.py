"""Shared within-class covariance (misfp_shared_cov): wire format, accounting, sampling."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from misfp import (ClassMixture, FeatureSpace, MixturePacket, corr_cholesky, deserialize_packet,
                   make_generator, packet_nbytes, pool_shared, sample_mixture, serialize_packet, synthesize)


def _packet(d=6, precision="float32", cov=True):
    g = torch.Generator().manual_seed(0)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    C = A @ A.T / d + torch.eye(d, dtype=torch.float64)
    cls = {c: ClassMixture(c, [3.0, 2.0], torch.randn(2, d, generator=g, dtype=torch.float64),
                           torch.rand(2, d, generator=g, dtype=torch.float64) + 0.1) for c in (0, 2)}
    sp = FeatureSpace("client_to_edge", d, (d, 1, 1), "client_to_edge/local")
    return MixturePacket(sp, "client_1", 3, cls, precision,
                         shared_cov=C if cov else None, shared_dof=40.0 if cov else 0.0), C


def test_roundtrip_and_exact_bytes():
    for prec in ("float32", "float64"):
        p, C = _packet(precision=prec)
        blob = serialize_packet(p)
        assert len(blob) == packet_nbytes(p)
        q = deserialize_packet(blob)
        assert q.shared_dof == 40.0
        assert torch.allclose(q.shared_cov, C, atol=1e-5 if prec == "float32" else 1e-12)
        assert torch.allclose(q.shared_cov, q.shared_cov.T)


def test_packet_without_cov_is_unchanged():
    p, _ = _packet(cov=False)
    assert b"shared_cov" not in p.header_bytes()
    q = deserialize_packet(serialize_packet(p))
    assert q.shared_cov is None and q.shared_dof == 0.0


def test_pool_shared_is_dof_weighted():
    a, Ca = _packet(); b, _ = _packet()
    b.shared_cov, b.shared_dof = Ca * 3.0, 120.0
    cov, dof = pool_shared([a, b, None])
    assert dof == 160.0
    assert torch.allclose(cov, (Ca * 40 + Ca * 3 * 120) / 160)
    assert pool_shared([None]) == (None, 0.0)


def test_sampling_default_unchanged_and_correlation_applied():
    p, C = _packet()
    cm = p.classes[0]
    s0, _ = sample_mixture(cm, 5, make_generator("a"), 1e-12)
    s1, _ = sample_mixture(cm, 5, make_generator("a"), 1e-12, None)
    assert torch.equal(s0, s1)
    # correlated draws reproduce the (shrunk) target correlation and keep the diagonal variance
    one = ClassMixture(0, [1.0], torch.zeros(1, 6), torch.ones(1, 6) * 4.0)
    chol = corr_cholesky(C, dof=1e9, shrink=0.0)
    x, _ = sample_mixture(one, 200000, make_generator("b"), 0.0, chol)
    emp = torch.corrcoef(x.T)
    sd = C.diag().sqrt()
    target = C / (sd[:, None] * sd[None, :])
    assert (emp - target).abs().max() < 0.02
    assert torch.allclose(x.var(0), torch.full((6,), 4.0, dtype=torch.float64), rtol=0.03)


def test_shrinkage_grows_when_dof_small():
    _, C = _packet()
    sd = C.diag().sqrt(); corr = C / (sd[:, None] * sd[None, :])
    L_big = corr_cholesky(C, dof=1e9, shrink=0.0); L_small = corr_cholesky(C, dof=1.0, shrink=0.0)
    off = lambda L: ((L @ L.T) - torch.eye(6, dtype=torch.float64)).abs().max()
    assert off(L_small) < off(L_big)


def test_synthesize_accepts_chol():
    p, C = _packet()
    chol = corr_cholesky(C, 40.0, 0.1)
    X, y, _ = synthesize(p.classes, 7, make_generator("c"), 1e-12, (6, 1, 1), corr_chol=chol)
    assert X.shape == (14, 6, 1, 1) and y.shape == (14,)


def test_barycenter_merge_rule():
    from misfp.merge import barycenter_two, greedy_merge_to_cap, pool_two
    a = (torch.tensor(3.0), torch.tensor([0.0, 0.0], dtype=torch.float64), torch.tensor([1.0, 4.0], dtype=torch.float64))
    b = (torch.tensor(1.0), torch.tensor([4.0, 0.0], dtype=torch.float64), torch.tensor([9.0, 4.0], dtype=torch.float64))
    n, mu, v = barycenter_two(*a, *b)
    assert float(n) == 4.0 and torch.allclose(mu, torch.tensor([1.0, 0.0], dtype=torch.float64))
    assert torch.allclose(v, torch.tensor([(0.75 * 1 + 0.25 * 3) ** 2, 4.0], dtype=torch.float64))  # std averaged, not variance
    # moment pooling keeps the between-mean spread; the barycentre drops it
    assert pool_two(*a, *b)[2][0] > v[0]
    cm = ClassMixture(0, [3.0, 1.0, 2.0], torch.randn(3, 2, dtype=torch.float64), torch.rand(3, 2, dtype=torch.float64) + 0.1)
    assert greedy_merge_to_cap(cm, 1, rule="barycenter").R == 1
    assert torch.equal(greedy_merge_to_cap(cm, 2).means, greedy_merge_to_cap(cm, 2, rule="moment").means)
