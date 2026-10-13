"""rowsolve.losses (the wrapped Gaussian, the cosine) against vkjet's oracle,
through a term on the GPU, and a wrapped fit."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
import rowsolve
from rowsolve import losses
from tests.common import device_under_test
from tests.test_solve import basis_matrix

KV = gsvk.KnotVector


# vkjet/eqrow.py's float64 oracles (soft_unwrap, wrapped_half_sq), copied:
# rowsolve does not depend on vkjet.
def soft_unwrap(r, m, tau):
    r = np.asarray(r, np.float64).copy()
    m = np.broadcast_to(np.asarray(m, np.float64), r.shape)
    if tau < 0:
        k = 2 * np.pi / m
        return np.sin(k * r) / k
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
    if tau < 0:
        k = 2 * np.pi / m
        return (1.0 - np.cos(k * r)) / (k * k)
    rr = r - m * np.round(r / m)
    s2 = np.maximum((tau * m) ** 2, (1e-3 * m) ** 2)
    u = np.stack([rr - m, rr, rr + m], 0)
    e = -0.5 * u * u / s2
    emax = e.max(0)
    return -s2 * (emax + np.log(np.exp(e - emax).sum(0)))


def oracle_rho(r, m, tau):
    """vkjet's loss less its value at 0: rowsolve's normalisation."""
    return wrapped_half_sq(r, m, tau) - wrapped_half_sq(np.zeros_like(r), m, tau)


class Oracle(unittest.TestCase):

    def test_on_numpy(self):
        """The losses evaluate on numpy as they trace: against vkjet's oracle
        in float64."""
        rng = np.random.default_rng(1)
        m = rng.uniform(0.3, 3.0, 20000)
        r = rng.uniform(-2.5, 2.5, 20000) * m
        for tau in (0.0, 0.05, 0.1, 0.25):
            np.testing.assert_allclose(losses.wrapped(r, m, tau), oracle_rho(r, m, tau),
                                       rtol=1e-12, atol=1e-15 * m.max() ** 2)
        np.testing.assert_allclose(losses.cosine(r, m), oracle_rho(r, m, -1.0),
                                   rtol=1e-10, atol=1e-15 * m.max() ** 2)
        self.assertEqual(float(losses.wrapped(np.zeros(1), 1.3, 0.25)[0]), 0.0)


class Terms(unittest.TestCase):
    """The losses in a bound term: the GPU's loss and gradient against the
    oracle's rho and psi (soft_unwrap) at the GPU's residuals."""

    def test_loss_and_gradient(self):
        dev = device_under_test()
        rng = np.random.default_rng(2)
        field = rowsolve.Field([KV(np.linspace(0, 1, 9))], order=4, levels=1, n_ch=1)
        A = field.space
        n = 3000
        x = rng.uniform(0, 1, (n, 1))
        m = rng.uniform(0.5, 1.5, n)
        coef = rng.standard_normal(field.shape).astype(np.float32)
        s = rng.uniform(-1, 1, n)
        B = basis_matrix(dev, A, x)
        for tau in (0.1, 0.25, -1.0):
            with self.subTest(tau=tau):
                if tau < 0:
                    loss = lambda r, p, k: losses.cosine(r, p[1])
                else:
                    loss = lambda r, p, k: losses.wrapped(r, p[1], k.tau)
                term = rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], x,
                                     payload=np.stack([s, m], 1), consts={'tau': tau}, loss=loss)
                fit = rowsolve.Fit(dev.tensor(coef), [term.bind(A, dev)])
                r = fit.residuals()[0][:, 0].astype(np.float64)
                g = fit.gradient(dev.zeros(field.shape), accumulate=False).numpy().ravel()
                psi = soft_unwrap(r, m, tau)
                want = B.T @ psi
                self.assertLess(np.abs(g - want).max() / np.abs(want).max(), 2e-5)
                L = oracle_rho(r, m, tau).sum()
                self.assertLess(abs(fit.loss() / L - 1), 1e-6)


class WrappedFit(unittest.TestCase):

    def test_recovers_the_truth_near_it(self):
        """Readings aliased by a period m = 1 (amplitude 1.4) and a curvature
        penalty. From near the truth the wrapped loss returns to it; the
        plain loss on the same readings fits the sawtooth. (From zero,
        smoothness alone does not choose the branches; vkjet's phantom adds
        physics rows.)"""
        dev = device_under_test()
        rng = np.random.default_rng(5)
        field = rowsolve.Field([KV(np.linspace(0, 1, 17)).left_pad(3).right_pad(3)], order=4,
                               levels=2, n_ch=1)
        f = lambda x: 1.4 * np.sin(2 * np.pi * x) + 0.3 * x
        n = 400
        x = rng.uniform(0, 1, (n, 1))
        s = f(x[:, 0]) + 0.02 * rng.standard_normal(n)
        s -= np.round(s)
        q = rowsolve.cell_samples(field, k=2, seed=1)
        pen = rowsolve.Term(lambda E, p, k: [k.w * E[0][0]], q, jet=[(0, 0)],
                            consts={'w': math.sqrt(0.5e-6)})
        gn = rowsolve.GaussNewton(steps=30, cg_iters=60)
        near = rowsolve.solve(field, [rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], x,
                                                    payload=f(x[:, 0]) + 0.2 * np.sin(5 * x[:, 0])),
                                      pen], gn, device=dev).coef.numpy()
        xt = np.linspace(0.005, 0.995, 500)[:, None]
        err = lambda res: np.abs(res(xt)[:, 0] - f(xt[:, 0])).max()
        for tau in (0.1, 0.25):
            data = rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], x, payload=s,
                                 consts={'tau': tau},
                                 loss=lambda r, p, k: losses.wrapped(r, 1.0, k.tau))
            res = rowsolve.solve(field, [data, pen], gn, device=dev, init=near)
            self.assertLess(err(res), 0.05)
            self.assertTrue(all(b <= a for a, b in zip(res.losses, res.losses[1:])))
        plain = rowsolve.solve(field, [rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], x,
                                                     payload=s), pen], gn, device=dev, init=near)
        self.assertGreater(err(plain), 0.5)


if __name__ == '__main__':
    unittest.main()
