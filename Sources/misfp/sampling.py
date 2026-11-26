"""Seeded synthesis from class-conditional diagonal mixtures.

For class c: draw component r ~ Categorical(pi_c), then

    z = mu_r + sqrt(max(v_r, eps)) * epsilon,   epsilon ~ N(0, I)

with label c for every component. Components are never averaged before
sampling. Class sampling priors (how many samples per class) are separate from
within-class component weights pi. No renormalization of samples is applied
(the H-SFP raw-space convention).
"""

from __future__ import annotations

import hashlib
from typing import Dict, Optional, Sequence

import torch

from .packets import ClassMixture


def derive_seed(*parts) -> int:
    """Stable 63-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def make_generator(*parts) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(derive_seed(*parts))
    return g


def corr_cholesky(cov: torch.Tensor, dof: float, shrink: float = 0.1) -> torch.Tensor:
    """Lower Cholesky factor of the shrunk correlation matrix of a shared covariance.

    Only the correlation structure is used, so each component keeps its own diagonal
    variance exactly (diagonal-moment preservation). Shrinkage toward the identity is
    max(shrink, d / (dof + d)): small dof (few underlying samples) -> stronger shrinkage."""
    d = cov.shape[0]
    cov = cov.to(torch.float64)
    sd = cov.diag().clamp_min(1e-12).sqrt()
    corr = cov / (sd[:, None] * sd[None, :])
    lam = min(1.0, max(float(shrink), d / (float(dof) + d)))
    eye = torch.eye(d, dtype=torch.float64)
    corr = (1.0 - lam) * corr + lam * eye
    return torch.linalg.cholesky(0.5 * (corr + corr.T) + 1e-6 * eye)


def _noise(n: int, d: int, gen: torch.Generator, corr_chol: Optional[torch.Tensor]) -> torch.Tensor:
    eps = torch.randn(n, d, generator=gen, dtype=torch.float64)
    return eps if corr_chol is None else eps @ corr_chol.T


def sample_mixture(cm: ClassMixture, n: int, gen: torch.Generator, var_floor: float = 0.0,
                   corr_chol: Optional[torch.Tensor] = None):
    """Returns (samples [n, d] float64, component index [n]).

    ``corr_chol`` (optional, from :func:`corr_cholesky`) correlates the noise across
    dimensions; ``None`` is the original independent diagonal sampling."""
    if n <= 0:
        return torch.empty(0, cm.d, dtype=torch.float64), torch.empty(0, dtype=torch.long)
    comp = torch.multinomial(cm.weights, n, replacement=True, generator=gen)
    std = cm.variances.clamp_min(var_floor).sqrt()
    eps = _noise(n, cm.d, gen, corr_chol)
    return cm.means[comp] + std[comp] * eps, comp


def sample_component(cm: ClassMixture, r: int, n: int, gen: torch.Generator,
                     var_floor: float = 0.0, corr_chol: Optional[torch.Tensor] = None) -> torch.Tensor:
    std = cm.variances[r].clamp_min(var_floor).sqrt()
    eps = _noise(n, cm.d, gen, corr_chol)
    return cm.means[r] + std * eps


def synthesize(classes: Dict[int, ClassMixture], n_per_class: int, gen: torch.Generator,
               var_floor: float = 0.0, feature_shape: Optional[Sequence[int]] = None,
               device="cpu", corr_chol: Optional[torch.Tensor] = None):
    """Balanced class prior (n_per_class each, as in H-SFP); within-class pi.

    Returns float32 features [N, *feature_shape], labels [N], component idx [N]."""
    feats, labels, comps = [], [], []
    for c in sorted(classes):
        z, r = sample_mixture(classes[c], n_per_class, gen, var_floor, corr_chol)
        feats.append(z)
        comps.append(r)
        labels.append(torch.full((n_per_class,), int(c), dtype=torch.long))
    if not feats:
        return (torch.empty(0, device=device), torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long))
    X = torch.cat(feats).float()
    if feature_shape is not None:
        X = X.reshape(X.shape[0], *feature_shape)
    return X.to(device), torch.cat(labels).to(device), torch.cat(comps)
