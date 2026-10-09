"""Gauss–Newton with Levenberg–Marquardt damping and a captured,
preconditioned CG solve per step (DESIGN.md §3)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

import gsvk
from gsvk import ops

__all__ = ['GaussNewton', 'Result', 'solve']

# Scalar slots of the solver's device tensor.
MU, RZ_A, RZ_B, PAP, GD, DDD, N_SLOTS = 0, 1, 2, 3, 4, 5, 8


def _jacobi(r, d, mu):
    """z = r / (d (1 + μ)), the diagonal of H + μ diag(H); 0 where nothing
    observes a coefficient (its row of H is 0)."""
    return ops.where(d > 0.0, r / (d * (1.0 + mu)), 0.0)


class _Programs:
    """The CG's Map programs, compiled once per process."""
    _done = False

    @classmethod
    def get(cls):
        if not cls._done:
            cls.init = gsvk.Map(
                lambda g, d, k: ([0.0 * g, -g, _jacobi(-g, d, k.mu), _jacobi(-g, d, k.mu)],
                                 -g * _jacobi(-g, d, k.mu)),
                k=('mu', 'rz'), sum='rz')
            cls.matvec = gsvk.Map(
                lambda ap, d, p, k: ([ap + k.mu * d * p], p * (ap + k.mu * d * p)),
                k=('mu', 'pap'), sum='pap')

            def update(x, r, p, ap, d, k):
                alpha = ops.where(k.pap > 0.0, k.rz / k.pap, 0.0)
                r1 = r - alpha * ap
                z = _jacobi(r1, d, k.mu)
                return [x + alpha * p, r1, z], r1 * z
            cls.update = gsvk.Map(update, k=('mu', 'rz', 'pap', 'rzn'), sum='rzn')
            cls.direction = gsvk.Map(
                lambda z, p, k: [z + ops.where(k.rz > 0.0, k.rzn / k.rz, 0.0) * p],
                k=('rz', 'rzn'))
            cls.dot = gsvk.Map(lambda a, b, k: ([], a * b), k=('out',), sum='out')
            cls.quad = gsvk.Map(lambda x, d, k: ([], x * d * x), k=('out',), sum='out')
            cls.add = gsvk.Map(lambda c, x, k: [c + x])
            cls._done = True
        return cls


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
            C.copy_(init)
        else:
            C.write(np.asarray(init, np.float32).reshape(field.shape))
    fit = gsvk.Fit(C, [t.bind(space, dev, t.order(space, dev)) for t in terms])
    return _GaussNewton(method, field, fit, C, dev, callback).run()


class _GaussNewton:

    def __init__(self, method, field, fit, C, dev, callback):
        self.m, self.field, self.fit, self.C, self.dev = method, field, fit, C, dev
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
        P, S = self.P, self.S
        x, r, z, p, ap, g, d = self.x, self.r, self.z, self.p, self.ap, self.g, self.d
        P.init([x, r, z, p], [g, d], k=S, at={'mu': MU, 'rz': RZ_A})
        for i in range(self.m.cg_iters):
            rz, rzn = (RZ_A, RZ_B) if i % 2 == 0 else (RZ_B, RZ_A)
            self.fit.hvp(p, ap, accumulate=False)
            P.matvec([ap], [ap, d, p], k=S, at={'mu': MU, 'pap': PAP})
            P.update([x, r, z], [x, r, p, ap, d], k=S,
                     at={'mu': MU, 'rz': rz, 'pap': PAP, 'rzn': rzn})
            P.direction([p], [z, p], k=S, at={'rz': rz, 'rzn': rzn})
        P.dot([], [g, x], k=S, at={'out': GD})
        P.quad([], [x, d], k=S, at={'out': DDD})
        self.backup.copy_(self.C)
        P.add([self.C], [self.C, x])
        self.fit.loss(self.loss_out)

    def _attempt(self, mu: float):
        s = np.zeros(N_SLOTS, np.float32)
        s[MU] = mu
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
                self.C.copy_(self.backup)             # back to c; g and D still hold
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
