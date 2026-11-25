"""The solve (docs/ROWSYSTEM.md §3): the solution of a row system on its
space, reached coarse to fine.

The solver owns how it gets there. v1:
- **A ladder of spaces.** Coarser B-spline spaces come from the system's
  space by knot removal (every other knot), each lying in the next. Each
  stage starts from the previous stage's solution, prolonged exactly
  (gsvk.prolongation); the first starts from zero.
- **Each stage** is Gauss–Newton with Levenberg–Marquardt damping, and a
  Jacobi-preconditioned CG solve per step, captured once and replayed.

``solve(system, device, budget, stop)`` returns a :class:`Solution`, which is
queried by calling it at positions or on a grid.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

import gsvk
from gsvk import ops

from . import fit as _fit
from .system import RowSystem, weight_spec

__all__ = ['Solution', 'Stop', 'solve']

# Scalar slots of the solver's device tensor.
MU, RZ_A, RZ_B, PAP, GD, DDD, FLOOR, N_SLOTS = 0, 1, 2, 3, 4, 5, 6, 8
#: Jacobi's floor, relative to max diag(H) at each linearisation.
JACOBI_FLOOR = 1e-2
#: Levenberg–Marquardt's μ: a relative inflation of the diagonal.
MU0, MU_MIN, MU_MAX = 1e-2, 1e-6, 1e3
#: The ladder's depth and per-stage budget when the caller gives none: the
#: validated in vivo ladder (docs/ROWSYSTEM.md §5). Provisional: the internal
#: rule is still to be decided (§8).
DEFAULT_STAGES = 4
DEFAULT_COARSE, DEFAULT_FINEST = (100, 60), (400, 60)


@dataclass(frozen=True)
class Stop:
    """When a stage stops before its step budget.

    rel         : the mean predicted relative decrease over ``window``
                  accepted steps below it (0: never)
    window      : the steps rel averages over
    max_rejects : consecutive rejected steps
    """
    rel: float = 0.0
    window: int = 5
    max_rejects: int = 10


def _jacobi(r, d, mu, floor):
    """z = r / (d (1 + μ) + floor), the diagonal of H + μ diag(H) with an
    absolute floor; 0 where nothing observes a coefficient (its row of H is 0)."""
    return ops.where(d > 0.0, r / (d * (1.0 + mu) + floor), 0.0)


class _Programs:
    """The CG's Map programs, compiled once per process."""
    _done = False

    @classmethod
    def get(cls):
        if not cls._done:
            cls.init = gsvk.Map(
                lambda g, d, k: ([0.0 * g, -g, _jacobi(-g, d, k.mu, k.floor),
                                  _jacobi(-g, d, k.mu, k.floor)],
                                 -g * _jacobi(-g, d, k.mu, k.floor)),
                k=('mu', 'floor', 'rz'), sum='rz')
            cls.matvec = gsvk.Map(
                lambda ap, d, p, k: ([ap + k.mu * d * p], p * (ap + k.mu * d * p)),
                k=('mu', 'pap'), sum='pap')

            def update(x, r, p, ap, d, k):
                alpha = ops.where(k.pap > 0.0, k.rz / k.pap, 0.0)
                r1 = r - alpha * ap
                z = _jacobi(r1, d, k.mu, k.floor)
                return [x + alpha * p, r1, z], r1 * z
            cls.update = gsvk.Map(update, k=('mu', 'floor', 'rz', 'pap', 'rzn'), sum='rzn')
            cls.direction = gsvk.Map(
                lambda z, p, k: [z + ops.where(k.rz > 0.0, k.rzn / k.rz, 0.0) * p],
                k=('rz', 'rzn'))
            cls.dot = gsvk.Map(lambda a, b, k: ([], a * b), k=('out',), sum='out')
            cls.max = gsvk.Map(lambda a, k: ([], a), k=('out',), max='out')
            cls.quad = gsvk.Map(lambda x, d, k: ([], x * d * x), k=('out',), sum='out')
            cls.add = gsvk.Map(lambda c, x, k: [c + x])
            cls._done = True
        return cls


# ---- the ladder ---------------------------------------------------------------------------------

def _coarser_kv(kv: gsvk.KnotVector) -> gsvk.KnotVector | None:
    """Every other distinct finite knot of kv, the ends kept, with each kept
    knot's multiplicity and kv's ±∞ ghosts; None below two intervals."""
    b = np.asarray(kv.base, np.float64)
    lo = int(np.sum(np.cumprod(b == -np.inf)))
    hi = int(np.sum(np.cumprod((b == np.inf)[::-1])))
    core = b[lo:len(b) - hi]
    u, mult = np.unique(core, return_counts=True)
    N = len(u) - 1
    if N < 2:
        return None
    keep = list(range(0, N + 1, 2))
    if keep[-1] != N:
        keep.append(N)
    return gsvk.KnotVector(np.concatenate([b[:lo], np.repeat(u[keep], mult[keep]),
                                           b[len(b) - hi:]]))


def _is_bspline(s: gsvk.Space1D) -> bool:
    try:
        ref = gsvk.bspline(s.kv, s.order)
    except gsvk.InvalidError:
        return False
    a, r = s.arrays(), ref.arrays()
    return all(a[k].shape == r[k].shape and np.array_equal(a[k], r[k]) for k in a)


def _coarser(s: gsvk.Space1D) -> gsvk.Space1D | None:
    """The B-spline space of s's order on every other knot of s's, or None
    when s is not a B-spline space or has too few knots."""
    if not _is_bspline(s):
        return None
    kv = _coarser_kv(s.kv)
    if kv is None:
        return None
    try:
        return gsvk.bspline(kv, s.order)
    except gsvk.InvalidError:
        return None


def ladder(space: gsvk.Space, stages: int) -> list:
    """Up to ``stages`` spaces, coarsest first, the last ``space``: each
    coarsens every axis that can be (a B-spline axis with enough knots)."""
    out = [space]
    for _ in range(stages - 1):
        dims, changed = [], False
        for s in out[0]:
            c = _coarser(s)
            dims.append(s if c is None else c)
            changed |= c is not None
        if not changed:
            break
        out.insert(0, gsvk.Space(dims))
    return out


# ---- the solve ----------------------------------------------------------------------------------

def _bind(t, kernels, space: gsvk.Space, dev: gsvk.Device) -> _fit.Term:
    """Term t on space: one tpb per slot (the space's dx chain), the
    positions encoded on its knot vectors and sorted by cell, the payload
    with the weight columns, the constants with the weight scalars."""
    tpbs = []
    for slot in t.slots:
        s = space
        for a in slot:
            s = s.dx(a)
        tpbs.append(s.on(dev)[1])
    axes, _ = space.on(dev)
    xw = dev.tensor(t.x.astype(np.float32))
    perm = gsvk.sort_plan(axes, xw).sample_indices.numpy().astype(np.int64)
    x = t.x[perm]
    enc = dev.empty(x.shape, gsvk.ENCODED)
    gsvk.encode(axes, dev.tensor(x.astype(np.float32)), enc)
    extra, consts, weights = weight_spec(t)
    pay = np.concatenate([t.payload, extra], axis=1)
    pay = dev.tensor(pay[perm].astype(np.float32)) if pay.shape[1] else None
    return _fit.Term(tpbs, t.residual, enc, pay, {**t.consts, **consts}, list(t.losses), weights,
                     kernels=kernels)


def solve(system: RowSystem, device: gsvk.Device | None = None, budget=None,
          stop: Stop | None = None) -> 'Solution':
    """The solution of ``system`` on its space (module docstring).

    device : a gsvk device (default ``gsvk.device()``).
    budget : per stage, coarsest first, ``(steps, cg_iters)``; its length is
             the number of stages. None: the internal default (DEFAULT_*).
    stop   : when a stage stops early (:class:`Stop`); None: ``Stop()``.
    """
    return _solve(system, device, budget, stop, capture=True)


def _solve(system, device, budget, stop, capture: bool) -> 'Solution':
    if not isinstance(system, RowSystem):
        raise TypeError(f'solve: a rowsolve.RowSystem, got {type(system).__name__}')
    dev = device or gsvk.device()
    stop = stop or Stop()
    if budget is None:
        stages = ladder(system.space, DEFAULT_STAGES)
        budget = [DEFAULT_COARSE] * (len(stages) - 1) + [DEFAULT_FINEST]
    else:
        budget = [(int(s), int(c)) for s, c in budget]
        if not budget or any(s < 0 or c < 1 for s, c in budget):
            raise ValueError(f'solve: budget {budget}: (steps >= 0, cg_iters >= 1) per stage')
        stages = ladder(system.space, len(budget))
        if len(stages) < len(budget):
            raise ValueError(f'solve: a budget of {len(budget)} stages; this space coarsens '
                             f'into {len(stages)} at most')
    kernels = [_fit.kernels(t, system.n_ch) for t in system.terms]
    t0 = time.perf_counter()
    coef, prev, diag = None, None, []
    for space, (steps, cg_iters) in zip(stages, budget):
        C = dev.zeros((*space.shape, system.n_ch))
        if coef is not None:
            gsvk.prolongation(prev, space).apply(coef, C, accumulate=False)
            coef.free()
        fit = _fit.Fit(C, [_bind(t, K, space, dev) for t, K in zip(system.terms, kernels)])
        d = _GaussNewton(steps, cg_iters, stop, fit, C, dev, capture).run()
        d['shape'] = space.shape
        diag.append(d)
        coef, prev = C, space
    return Solution(system, coef, dict(stages=diag, seconds=time.perf_counter() - t0))


class _GaussNewton:
    """One stage: Gauss–Newton with Levenberg–Marquardt damping on
    ``H + μ diag(H)`` and a Jacobi CG solve per step."""

    def __init__(self, steps, cg_iters, stop, fit, C, dev, capture=True):
        self.steps, self.cg_iters, self.stop = steps, cg_iters, stop
        self.fit, self.C, self.dev, self.capture = fit, C, dev, capture
        self.floor_abs = 0.0            # JACOBI_FLOOR · max diag(H) at the linearisation
        shape = C.shape
        self.g, self.d = dev.zeros(shape), dev.zeros(shape)
        self.x, self.r, self.z, self.p = (dev.zeros(shape) for _ in range(4))
        self.ap, self.backup = dev.zeros(shape), dev.zeros(shape)
        self.S = dev.zeros((N_SLOTS,))
        self.loss_out = dev.zeros((2,))
        self.P = _Programs.get()
        self.cg = None

    def _cg_and_trial(self):
        """The step's calls: the CG solve of (H + μD) x = -g from x = 0, the
        dots of the predicted decrease, the trial point c + x and its loss."""
        P, S = self.P, self.S
        x, r, z, p, ap, g, d = self.x, self.r, self.z, self.p, self.ap, self.g, self.d
        P.init([x, r, z, p], [g, d], k=S, at={'mu': MU, 'floor': FLOOR, 'rz': RZ_A})
        for i in range(self.cg_iters):
            rz, rzn = (RZ_A, RZ_B) if i % 2 == 0 else (RZ_B, RZ_A)
            self.fit.hvp(p, ap, accumulate=False)
            P.matvec([ap], [ap, d, p], k=S, at={'mu': MU, 'pap': PAP})
            P.update([x, r, z], [x, r, p, ap, d], k=S,
                     at={'mu': MU, 'floor': FLOOR, 'rz': rz, 'pap': PAP, 'rzn': rzn})
            P.direction([p], [z, p], k=S, at={'rz': rz, 'rzn': rzn})
        P.dot([], [g, x], k=S, at={'out': GD})
        P.quad([], [x, d], k=S, at={'out': DDD})
        self.backup.copy_from(self.C)
        P.add([self.C], [self.C, x])
        self.fit.loss(self.loss_out)

    def _attempt(self, mu: float):
        s = np.zeros(N_SLOTS, np.float32)
        s[MU], s[FLOOR] = mu, self.floor_abs
        self.S.write(s)
        if not self.capture:
            self._cg_and_trial()
        elif self.cg is None:
            with self.dev.capture() as cg:
                self._cg_and_trial()
            self.cg = cg
        else:
            self.cg.replay()
        vals = self.S.numpy()
        lo = self.loss_out.numpy()
        loss = float(lo[0]) + float(lo[1])
        pred = 0.5 * (mu * float(vals[DDD]) - float(vals[GD]))
        return loss, pred

    def run(self) -> dict:
        fit, stop = self.fit, self.stop
        t0 = time.perf_counter()
        loss = fit.loss()
        losses = [loss]
        mu, nu = MU0, 2.0
        diag = dict(steps=0, accepted=0, rejected=0, mu=[], rho=[], pred_rel=[], reason='steps')
        rejects = 0
        need_linearise = True
        for step in range(self.steps):
            if need_linearise:
                fit.gradient(self.g, accumulate=False)
                fit.diagonal(self.d, accumulate=False)
                self.P.max([], [self.d], k=self.S, at={'out': FLOOR})
                self.floor_abs = JACOBI_FLOOR * float(self.S.numpy()[FLOOR])
                need_linearise = False
            new, pred = self._attempt(mu)
            diag['steps'] = step + 1
            actual = loss - new
            rho = actual / pred if pred > 0 else -math.inf
            if math.isfinite(new) and actual > 0 and rho > 0:
                loss = new
                losses.append(loss)
                mu = max(mu * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), MU_MIN)
                nu, rejects = 2.0, 0
                diag['accepted'] += 1
                diag['rho'].append(rho)
                diag['pred_rel'].append(pred / max(loss + actual, 1e-300))
                need_linearise = True
            else:
                self.C.copy_from(self.backup)             # back to c; g and D still hold
                mu = min(mu * nu, MU_MAX)
                nu *= 2.0
                rejects += 1
                diag['rejected'] += 1
            diag['mu'].append(mu)
            if rejects > stop.max_rejects:
                diag['reason'] = 'rejects'
                break
            pr = diag['pred_rel']
            if stop.rel > 0 and len(pr) >= stop.window and np.mean(pr[-stop.window:]) < stop.rel:
                diag['reason'] = 'stop_rel'
                break
        diag['losses'] = losses
        diag['seconds'] = time.perf_counter() - t0
        return diag


class Solution:
    """The solution of a row system on its space: ``solution(x)`` at
    positions, ``solution.grid(*coords)`` on a tensor grid.

    system      : the RowSystem solved
    coef        : the coefficients, a gsvk.Tensor ``(*space.shape, n_ch)``
    diagnostics : ``stages`` (per stage: shape, steps, accepted, rejected,
                  losses, μ, reason, seconds) and ``seconds``
    """

    def __init__(self, system: RowSystem, coef: gsvk.Tensor, diagnostics: dict):
        self.system, self.coef, self.diagnostics = system, coef, diagnostics

    @property
    def space(self) -> gsvk.Space:
        return self.system.space

    @property
    def loss(self) -> float:
        """The objective at the solution: the last stage's last loss."""
        return self.diagnostics['stages'][-1]['losses'][-1]

    def coefficients(self) -> np.ndarray:
        return self.coef.numpy()

    def __call__(self, x) -> np.ndarray:
        """The solution at positions x, ``(n, ndim)`` in the space's
        coordinates: ``(n, n_ch)``. A masked position (NaN) reads NaN."""
        x = np.asarray(x, np.float64)
        if x.ndim != 2 or x.shape[1] != self.space.ndim:
            raise ValueError(f'Solution: x must be (n, {self.space.ndim}), got {x.shape}')
        X = self.coef.device.tensor(x.astype(np.float32))
        return ((X @ self.space) @ self.coef).numpy()

    def grid(self, *coords) -> np.ndarray:
        """The solution on the tensor grid of ``coords``, one 1D array per
        axis: ``(*[len(c) for c in coords], n_ch)``."""
        if len(coords) != self.space.ndim:
            raise ValueError(f'Solution.grid: {len(coords)} coordinate arrays for '
                             f'{self.space.ndim} axes')
        mesh = np.meshgrid(*[np.asarray(c, np.float64).reshape(-1) for c in coords],
                           indexing='ij')
        shape = mesh[0].shape
        return self(np.stack([m.reshape(-1) for m in mesh], 1)).reshape(*shape, -1)

    def __repr__(self):
        return (f'Solution(shape={self.coef.shape}, loss={self.loss:.6g}, '
                f'stages={[d["shape"] for d in self.diagnostics["stages"]]})')
