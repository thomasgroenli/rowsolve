"""rowsolve.losses (the wrapped Gaussian) against a float64 oracle, through a
term on the GPU, and a wrapped fit."""

from __future__ import annotations

import unittest

import numpy as np

import gsvk
import rowsolve
from rowsolve import losses
from tests.common import device_under_test
from tests.test_solve import DATA, basis_matrix

KV = gsvk.KnotVector


# Float64 oracles of the wrapped Gaussian over three branches: its derivative
# (the soft-unwrapped residual) and its value.
def soft_unwrap(r, m, tau):
    r = np.asarray(r, np.float64).copy()
    m = np.broadcast_to(np.asarray(m, np.float64), r.shape)
    rr = r - m * np.round(r / m)
    s2 = np.maximum((tau * m) ** 2, (1e-3 * m) ** 2)
    u = np.stack([rr - m, rr, rr + m], 0)
    e = -0.5 * u * u / s2
    e -= e.max(0)
    w = np.exp(e)
    return (w * u).sum(0) / w.sum(0)


def wrapped_half_sq(r, m, tau):
    r = np.asarray(r, np.float64)
    m = np.broadcast_to(np.asarray(m, np.float64), r.shape)
    rr = r - m * np.round(r / m)
    s2 = np.maximum((tau * m) ** 2, (1e-3 * m) ** 2)
    u = np.stack([rr - m, rr, rr + m], 0)
    e = -0.5 * u * u / s2
    emax = e.max(0)
    return -s2 * (emax + np.log(np.exp(e - emax).sum(0)))


def oracle_rho(r, m, tau):
    """The loss less its value at 0: rowsolve's normalisation."""
    return wrapped_half_sq(r, m, tau) - wrapped_half_sq(np.zeros_like(r), m, tau)


class Oracle(unittest.TestCase):

    def test_on_numpy(self):
        """The loss evaluates on numpy as it traces: against the float64
        oracle."""
        rng = np.random.default_rng(1)
        m = rng.uniform(0.3, 3.0, 20000)
        r = rng.uniform(-2.5, 2.5, 20000) * m
        for tau in (0.0, 0.05, 0.1, 0.25):
            np.testing.assert_allclose(losses.wrapped(r, m, tau), oracle_rho(r, m, tau),
                                       rtol=1e-12, atol=1e-15 * m.max() ** 2)
        self.assertEqual(float(losses.wrapped(np.zeros(1), 1.3, 0.25)[0]), 0.0)


class Terms(unittest.TestCase):
    """The loss in a system's term: the GPU's loss and gradient against the
    oracle's rho and psi (soft_unwrap) at the residuals, per-row periods
    from the payload."""

    def test_loss_and_gradient(self):
        from rowsolve import fit
        from rowsolve.solve import _bind
        dev = device_under_test()
        rng = np.random.default_rng(2)
        space = gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 9)), 4)])
        n = 3000
        x = rng.uniform(0, 1, (n, 1))
        m = rng.uniform(0.5, 1.5, n)
        coef = rng.standard_normal(space.shape + (1,)).astype(np.float32)
        s = rng.uniform(-1, 1, n)
        B = basis_matrix(dev, space, x)
        r = B @ coef.ravel().astype(np.float64) - s
        loss = gsvk.Program(lambda r, p, k: losses.wrapped(r, p[1], k.tau), ('value', 'row'))
        for tau in (0.1, 0.25):
            with self.subTest(tau=tau):
                t = rowsolve.Term('wrapped', x, DATA, payload=np.stack([s, m], 1),
                                  consts={'tau': tau}, loss=loss, weight=1.0)
                f = fit.Fit(dev.tensor(coef), [_bind(t, fit.kernels(t, 1), space, dev)])
                g = f.gradient(dev.zeros(coef.shape), accumulate=False).numpy().ravel()
                want = B.T @ soft_unwrap(r, m, tau)
                self.assertLess(np.abs(g - want).max() / np.abs(want).max(), 2e-5)
                self.assertLess(abs(f.loss() / oracle_rho(r, m, tau).sum() - 1), 1e-5)


class WrappedFit(unittest.TestCase):

    def test_whole_periods_do_not_move_it(self):
        """Readings of a smooth truth (|f| < m/2, m = 1), 30% of them
        displaced by a whole period: the wrapped loss sees no difference and
        recovers the truth coarse to fine from zero; the plain loss is pulled
        off it by the displaced readings."""
        dev = device_under_test()
        rng = np.random.default_rng(5)
        space = gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 33)).left_pad(3).right_pad(3), 4)])
        f = lambda x: 0.3 * np.sin(2 * np.pi * x) + 0.1 * x            # noqa: E731
        n = 800
        x = rng.uniform(0, 1, (n, 1))
        s = f(x[:, 0]) + 0.01 * rng.standard_normal(n) \
            + rng.choice([-1.0, 0.0, 1.0], n, p=[0.15, 0.7, 0.15])
        q = np.linspace(0.001, 0.999, 300)[:, None]
        pen = rowsolve.Term('curvature', q, gsvk.Program(lambda E, p, k: [E[0][0]],
                                                         ('basis', 'row')),
                            slots=[(0, 0)], weight=1e-7)
        wrapped = gsvk.Program(lambda r, p, k: losses.wrapped(r, 1.0, k.tau), ('value', 'row'))
        xt = np.linspace(0.01, 0.99, 200)[:, None]

        def err(sol):
            return np.abs(sol(xt)[:, 0] - f(xt[:, 0])).max()
        budget = [(20, 60)] * 3
        for tau in (0.1, 0.25):
            data = rowsolve.Term('data', x, DATA, payload=s, consts={'tau': tau}, loss=wrapped,
                                 weight=1.0)
            sol = rowsolve.solve(rowsolve.RowSystem(space, 1, [data, pen]), dev, budget=budget)
            self.assertLess(err(sol), 0.03, tau)
        plain = rowsolve.Term('data', x, DATA, payload=s, weight=1.0)
        sol = rowsolve.solve(rowsolve.RowSystem(space, 1, [plain, pen]), dev, budget=budget)
        self.assertGreater(err(sol), 0.1)


if __name__ == '__main__':
    unittest.main()
