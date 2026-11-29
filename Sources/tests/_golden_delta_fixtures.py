"""Fixtures + digest used to pin ``delta_greedy`` to the pre-ablation merge code.

``GOLDEN`` (in test_misfp_math.py) was computed from the unmodified misfp/merge.py at git rev
dfe4ca2, before the merge-rule ablation was added. Regenerate only from a *legacy* checkout,
never to make a failing test pass.
"""
import hashlib
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from misfp import ClassMixture, FeatureSpace, MixturePacket, compress_classes, serialize_packet  # noqa: E402
from misfp.merge import greedy_merge_to_cap  # noqa: E402
from misfp.packets import CLASS_OVERHEAD_BYTES, component_nbytes  # noqa: E402


def fixtures():
    """Deterministic class dicts (several classes, R in 1..9, d in {3, 8}, ties included)."""
    out = []
    for seed, d, Rs in [(11, 3, [5, 2, 9]), (12, 8, [7, 4, 1, 6]), (13, 3, [6, 6, 3])]:
        g = torch.Generator().manual_seed(seed)
        classes = {}
        for c, R in enumerate(Rs):
            n = torch.randint(1, 40, (R,), generator=g).double()
            mu = torch.randn(R, d, generator=g, dtype=torch.float64) * 2
            v = torch.rand(R, d, generator=g, dtype=torch.float64) + 0.05
            if R >= 4:  # an exact duplicate pair (ties in Delta and in canonical order)
                n[1], mu[1], v[1] = n[0], mu[0], v[0]
            classes[c] = ClassMixture(c, n, mu, v)
        out.append((d, classes))
    return out


def _packet(d, classes):
    return MixturePacket(FeatureSpace("client_to_edge", d, (d,), "client_to_edge/local"),
                         "src", 1, classes, "float32")


def digest_all(compress=compress_classes, cap_fn=greedy_merge_to_cap, **kw):
    h = hashlib.sha256()
    for d, classes in fixtures():
        per = component_nbytes(d, "float32")
        hlen = len(_packet(d, classes).header_bytes())

        def nbytes(cl, hlen=hlen, per=per):
            return 8 + hlen + sum(CLASS_OVERHEAD_BYTES + cm.R * per for cm in cl.values())

        for cap in (None, 4, 2, 1):
            out, rep = compress(classes, cap, **kw)
            h.update(serialize_packet(_packet(d, out)))
            h.update(repr([(e.class_id, e.cost, e.n_a, e.n_b) for e in rep.events]).encode())
        full = nbytes(classes)
        for frac in (0.8, 0.5, 0.3):
            out, rep = compress(classes, None, int(frac * full), nbytes, per, **kw)
            h.update(serialize_packet(_packet(d, out)))
            h.update(repr([(e.class_id, e.cost, e.n_a, e.n_b) for e in rep.events]).encode())
            h.update(rep.status.encode())
        for c, cm in classes.items():
            h.update(serialize_packet(_packet(d, {c: cap_fn(cm, 2, **kw)})))
    return h.hexdigest()


if __name__ == "__main__":
    print(digest_all())
