"""Per-residual losses (docs/LOSS.md).

Each is a function of a residual ``r`` and its parameters, written in
``gsvk.ops``: a term's loss Program traces it, ``gsvk.Program(lambda r, p, k:
wrapped(r, k.m, k.tau), ('value', 'row'))``, and it evaluates on numpy arrays
the same way. Each is normalised to ½r² at r = 0 (ρ(0) = 0, ρ''(0) = 1) and
has ρ'' ≤ 1 everywhere, so the default Gauss–Newton weight W = 1 bounds its
curvature: a step that lowers the model lowers the loss.
"""

from __future__ import annotations

from gsvk import ops

__all__ = ['wrapped']


def wrapped(r, m, tau):
    """The wrapped Gaussian of an aliased reading: r ≡ 0 (mod m) at
    temperature σ = τ·m, over the branches −1, 0, 1, less its value at 0:

        ρ = −σ² log Σ_b exp(−(wrap(r, m) + b·m)² / 2σ²) + σ² log(1 + 2 e^{−m²/2σ²})

    Its derivative is the soft-unwrapped residual. Under Gauss–Newton with
    W = 1 it is a soft EM: each step solves against a soft-unwrapped target.
    σ has a floor of 1e-3·m, so τ = 0 is the sawtooth ½wrap(r)² to
    float32's precision. m > 0; τ up to about 0.3 (three branches stop being smooth at half a
    period above it).

    Written with the centre branch factored out: on [−m/2, m/2] it dominates,
    the others enter through log1p of exponents ≤ 0, and ρ(0) is exactly 0,
    so the loss sum keeps its digits near convergence (docs/LOSS.md §6)."""
    s2 = ops.max((tau * m) ** 2, (1e-3 * m) ** 2)
    rr = ops.wrap(r, m)
    em = ops.exp(-m * (m - 2 * rr) / (2 * s2))      # the −1 and +1 branches,
    ep = ops.exp(-m * (m + 2 * rr) / (2 * s2))      # relative to the centre
    c = 2 * ops.exp(-m * m / (2 * s2))
    return 0.5 * rr * rr - s2 * ops.log1p(em + ep) + s2 * ops.log1p(c)

