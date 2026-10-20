"""Gauss–Newton with Levenberg–Marquardt damping and a captured,
preconditioned CG solve per step (DESIGN.md §3)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

import gsvk
from gsvk import ops

from .fit import Fit

__all__ = ['BPX', 'GaussNewton', 'Jacobi', 'Result', 'solve']

# Scalar slots of the solver's device tensor.
MU, RZ_A, RZ_B, PAP, GD, DDD, FLOOR, N_SLOTS = 0, 1, 2, 3, 4, 5, 6, 8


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
            # the general preconditioner's passes: z comes from the preconditioner
            cls.init_r = gsvk.Map(lambda g, k: [0.0 * g, -g])
            cls.first = gsvk.Map(lambda r, z, k: ([z], r * z), k=('rz',), sum='rz')

            def update_xr(x, r, p, ap, k):
                alpha = ops.where(k.pap > 0.0, k.rz / k.pap, 0.0)
                return [x + alpha * p, r - alpha * ap]
            cls.update_xr = gsvk.Map(update_xr, k=('rz', 'pap'))
            cls.mul = gsvk.Map(lambda a, b, k: [a * b])
            cls.dot = gsvk.Map(lambda a, b, k: ([], a * b), k=('out',), sum='out')
            cls.max = gsvk.Map(lambda a, k: ([], a), k=('out',), max='out')
            cls.inv_floor = gsvk.Map(lambda d, k: [1.0 / (d + k.floor)], k=('floor',))
            cls.quad = gsvk.Map(lambda x, d, k: ([], x * d * x), k=('out',), sum='out')
            cls.add = gsvk.Map(lambda c, x, k: [c + x])
            cls._done = True
        return cls


class Jacobi:
    """z = r / (d (1 + μ) + floor · max d), d = diag(H): the diagonal of the
    damped system, floored as BPX floors each level; 0 where nothing observes
    a coefficient. Fused into the CG's update pass. ``max d`` is read at each
    linearisation.

    The floor bounds the step on coefficients that only the tails of the
    basis reach (d down to 1e-41 of max d in vivo): there r / d is huge, the
    Marquardt damping μ·diag(H) shrinks with d and bounds nothing, and a term
    whose Jacobian vanishes at the linearisation (v·∇I at v = I = 0) sees the
    step only at the trial point. floor = 0 is the unfloored diagonal."""

    def __init__(self, floor: float = 1e-2):
        self.floor = float(floor)

    def __repr__(self):
        return f'Jacobi(floor={self.floor})'


class BPX:
    """The BPX multilevel preconditioner (DESIGN.md §4), vkjet's formula:

        z = r / (d_L + f_L) + Σ_{l<L} P_l [ (P_lᵀ r) / (d_l + f_l) ],   f_l = floor · max d_l

    ``d_l`` is diag(JᵀJ) of the same terms bound to level ``l``'s space at
    coefficients 0, computed once per solve; ``P_l`` the exact
    prolongation from level ``l`` to the finest (a gsvk.Kron), composed with
    a pruned L2 projection when the field has a non-nested ``top``. The
    damping μ does not enter (as in vkjet)."""

    def __init__(self, floor: float = 1e-2, prune: float = 0.02):
        self.floor, self.prune = float(floor), float(prune)

    def setup(self, field, terms, dev, programs):
        return _BPXState(self, field, terms, dev, programs)

    def __repr__(self):
        return f'BPX(floor={self.floor}, prune={self.prune})'


class _BPXState:

    def __init__(self, bpx, field, terms, dev, P):
        self.P = P
        fine = field.levels[-1]
        orders = [t.order(field.space, dev) for t in terms]
        self.inv = []                  # 1 / (d + floor max d) per level, the finest first
        self.kron, self.buf = [], []
        S = dev.zeros((1,))
        spaces = [field.space] + list(field.levels[:-1])
        for lv, space in enumerate(spaces):
            shape = (*space.shape, field.n_ch)
            fit = Fit(dev.zeros(shape), [t.bind(space, dev, o) for t, o in zip(terms, orders)])
            d = dev.zeros(shape)
            fit.diagonal(d, accumulate=False)
            P.max([], [d], k=S, at={'out': 0})
            dmax = float(S.numpy()[0])
            inv = dev.empty(shape)
            P.inv_floor([inv], [d], k=dev.tensor(np.array([bpx.floor * dmax], np.float32)),
                        at={'floor': 0})
            self.inv.append(inv)
            if lv == 0:
                continue
            K = gsvk.prolongation(space, fine)
            if field.top is not None:
                Q = gsvk.projection(fine, field.top)
                K = gsvk.Kron([q.prune(bpx.prune) @ k for q, k in zip(Q.mats, K.mats)])
            buf = dev.zeros(shape)
            fine_shape = (*field.space.shape, field.n_ch)
            K.T.tune(dev.zeros(fine_shape))          # uploads; the faster pass order
            K.tune(buf)
            self.kron.append(K)
            self.buf.append(buf)

    def apply(self, r, z):
        P = self.P
        P.mul([z], [r, self.inv[0]])
        for K, buf, inv in zip(self.kron, self.buf, self.inv[1:]):
            K.T.apply(r, buf, accumulate=False)
            P.mul([buf], [buf, inv])
            K.apply(buf, z)


@dataclass
class GaussNewton:
    """The method (DESIGN.md §3): Levenberg–Marquardt on ``H + μ diag(H)``.

    steps      : the step budget (accepted or not).
    cg_iters   : CG iterations per step (fixed: the solve is one capture).
    mu, mu_min, mu_max : μ, a relative inflation of the diagonal.
    stop_rel   : stop when the mean predicted relative decrease over
                 ``stop_window`` accepted steps falls below it (0: never).
    max_rejects: consecutive rejections before the solve stops.
    capture    : record the CG solve once and replay it (False: issue the
                 calls every time; the same arithmetic).
    precond    : :class:`Jacobi` (default) or :class:`BPX`.
    """
    steps: int = 50
    cg_iters: int = 24
    mu: float = 1e-2
    mu_min: float = 1e-6
    mu_max: float = 1e3
    stop_rel: float = 0.0
    stop_window: int = 5
    max_rejects: int = 10
    capture: bool = True
    precond: object = None


class Result:
    """A solve's outcome: ``coef`` (the coefficient tensor), ``field``,
    ``losses`` (after each accepted step, the first the initial loss),
    ``diagnostics``; ``result(x)`` evaluates the fit at world positions and
    ``result.dx(d, k)(x)`` its derivatives."""

    def __init__(self, field, coef: gsvk.Tensor, losses, diagnostics):
        self.field, self.coef, self.losses, self.diagnostics = field, coef, losses, diagnostics

    @property
    def loss(self) -> float:
        return self.losses[-1]

    def _eval(self, space, x):
        dev = self.coef.device
        X = dev.tensor(np.asarray(x, np.float32))
        return ((X @ space) @ self.coef).numpy()

    def __call__(self, x) -> np.ndarray:
        return self._eval(self.field.space, x)

    def dx(self, d: int, k: int = 1):
        space = self.field.space.dx(d, k)
        return lambda x: self._eval(space, x)

    def __repr__(self):
        return (f'Result(loss={self.loss:.6g}, steps={self.diagnostics["steps"]}, '
                f'reason={self.diagnostics["reason"]!r})')


def solve(field, terms, method: GaussNewton | None = None, *, device: gsvk.Device | None = None,
          init=None, callback=None) -> Result:
    """Minimize ``½ Σ r²`` over ``terms`` for the coefficients of ``field``.

    device   : a gsvk device (default ``gsvk.device()``).
    init     : initial coefficients, ``field.shape`` (numpy or a Tensor);
               default 0.
    callback : called after every step with a dict of the step's numbers.
    """
    method = method or GaussNewton()
    dev = device or gsvk.device()
    space = field.space
    terms = list(terms)
    C = dev.zeros(field.shape)
    if init is not None:
        if isinstance(init, gsvk.Tensor):
            C.copy_from(init)
        else:
            C.write(np.asarray(init, np.float32).reshape(field.shape))
    fit = Fit(C, [t.bind(space, dev, t.order(space, dev)) for t in terms])
    pre = method.precond if method.precond is not None else Jacobi()
    state = None if isinstance(pre, Jacobi) else pre.setup(field, terms, dev, _Programs.get())
    return _GaussNewton(method, field, fit, C, dev, callback, state,
                        pre.floor if state is None else 0.0).run()


class _GaussNewton:

    def __init__(self, method, field, fit, C, dev, callback, precond=None, floor=1e-2):
        self.m, self.field, self.fit, self.C, self.dev = method, field, fit, C, dev
        self.precond = precond          # None: Jacobi, fused into the passes
        self.floor = floor              # Jacobi's, relative to max diag(H)
        self.floor_abs = 0.0            # floor · max diag(H) at the linearisation
        self.callback = callback
        shape = field.shape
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
        P, S, M = self.P, self.S, self.precond
        x, r, z, p, ap, g, d = self.x, self.r, self.z, self.p, self.ap, self.g, self.d
        if M is None:
            P.init([x, r, z, p], [g, d], k=S, at={'mu': MU, 'floor': FLOOR, 'rz': RZ_A})
        else:
            P.init_r([x, r], [g])
            M.apply(r, z)
            P.first([p], [r, z], k=S, at={'rz': RZ_A})
        for i in range(self.m.cg_iters):
            rz, rzn = (RZ_A, RZ_B) if i % 2 == 0 else (RZ_B, RZ_A)
            self.fit.hvp(p, ap, accumulate=False)
            P.matvec([ap], [ap, d, p], k=S, at={'mu': MU, 'pap': PAP})
            if M is None:
                P.update([x, r, z], [x, r, p, ap, d], k=S,
                         at={'mu': MU, 'floor': FLOOR, 'rz': rz, 'pap': PAP, 'rzn': rzn})
            else:
                P.update_xr([x, r], [x, r, p, ap], k=S, at={'rz': rz, 'pap': PAP})
                M.apply(r, z)
                P.dot([], [r, z], k=S, at={'out': rzn})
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
        if not self.m.capture:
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

    def run(self) -> Result:
        m, fit = self.m, self.fit
        t0 = time.perf_counter()
        loss = fit.loss()
        losses = [loss]
        mu, nu = m.mu, 2.0
        diag = dict(steps=0, accepted=0, rejected=0, mu=[], rho=[], pred_rel=[], reason='steps')
        rejects = 0
        need_linearise = True
        for step in range(m.steps):
            if need_linearise:
                fit.gradient(self.g, accumulate=False)
                fit.diagonal(self.d, accumulate=False)
                if self.precond is None and self.floor > 0:
                    self.P.max([], [self.d], k=self.S, at={'out': FLOOR})
                    self.floor_abs = self.floor * float(self.S.numpy()[FLOOR])
                need_linearise = False
            new, pred = self._attempt(mu)
            diag['steps'] = step + 1
            actual = loss - new
            rho = actual / pred if pred > 0 else -math.inf
            if math.isfinite(new) and actual > 0 and rho > 0:
                loss = new
                losses.append(loss)
                mu = max(mu * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), m.mu_min)
                nu, rejects = 2.0, 0
                diag['accepted'] += 1
                diag['rho'].append(rho)
                diag['pred_rel'].append(pred / max(loss + actual, 1e-300))
                need_linearise = True
            else:
                self.C.copy_from(self.backup)             # back to c; g and D still hold
                mu = min(mu * nu, m.mu_max)
                nu *= 2.0
                rejects += 1
                diag['rejected'] += 1
            diag['mu'].append(mu)
            if self.callback is not None:
                self.callback(dict(step=step, loss=loss, accepted=rejects == 0, mu=mu,
                                   rho=rho, pred=pred))
            if rejects > m.max_rejects:
                diag['reason'] = 'rejects'
                break
            pr = diag['pred_rel']
            if m.stop_rel > 0 and len(pr) >= m.stop_window \
                    and np.mean(pr[-m.stop_window:]) < m.stop_rel:
                diag['reason'] = 'stop_rel'
                break
        diag['seconds'] = time.perf_counter() - t0
        return Result(self.field, self.C, losses, diag)
