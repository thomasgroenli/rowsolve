"""The Gauss–Newton solve with Jacobi CG (DESIGN.md §3) against dense
float64 references."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
import rowsolve
from tests.common import device_under_test

KV = gsvk.KnotVector


def basis_matrix(dev, space, x, deriv=None):
    """(n, n_coef): every basis function (or a derivative) at x, on the GPU:
    one unit coefficient vector per channel."""
    n_coef = math.prod(space.shape)
    eye = np.eye(n_coef, dtype=np.float32).reshape(*space.shape, n_coef)
    s = space if deriv is None else space.dx(*deriv)
    X = dev.tensor(np.asarray(x, np.float32))
    return ((X @ s) @ dev.tensor(eye)).numpy().astype(np.float64)


class LinearProblems(unittest.TestCase):
    """Data plus a second-derivative penalty: one linear least-squares
    problem, against numpy's lstsq."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(71)
        kx = KV(np.linspace(0.0, 1.0, 7)).left_pad(3).right_pad(3)
        ky = KV(np.linspace(0.0, 2.0, 6))
        self.field = rowsolve.Field([kx, ky], order=4, levels=1, n_ch=1)
        n = 600
        self.x = np.stack([self.rng.uniform(0.0, 1.0, n), self.rng.uniform(0.0, 2.0, n)], 1)
        self.y = np.sin(3 * self.x[:, 0]) * np.cos(np.pi * self.x[:, 1]) \
            + 0.05 * self.rng.standard_normal(n)
        self.q = rowsolve.cell_samples(self.field, k=2, seed=3)
        lam = 1e-3
        self.terms = [
            rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], self.x, payload=self.y),
            rowsolve.Term(lambda E, p, k: [k.w * E[0][0], k.w * E[1][0]], self.q,
                          jet=[(0, 0), (1, 1)], consts={'w': math.sqrt(lam / 2)}),
        ]
        A = self.field.space
        J = np.vstack([basis_matrix(self.dev, A, self.x),
                       math.sqrt(lam / 2) * basis_matrix(self.dev, A, self.q, (0, 2)),
                       math.sqrt(lam / 2) * basis_matrix(self.dev, A, self.q, (1, 2))])
        b = np.concatenate([self.y, np.zeros(2 * len(self.q))])
        self.c_ref = np.linalg.lstsq(J, b, rcond=None)[0]
        self.L_ref = 0.5 * np.sum((J @ self.c_ref - b) ** 2)
        self.n_coef = J.shape[1]

    def test_against_lstsq(self):
        res = rowsolve.solve(self.field, self.terms,
                             rowsolve.GaussNewton(steps=4, cg_iters=self.n_coef), device=self.dev)
        self.assertLess(abs(res.loss / self.L_ref - 1), 1e-4)
        c = res.coef.numpy().ravel()
        self.assertLess(np.abs(c - self.c_ref).max() / np.abs(self.c_ref).max(), 2e-3)
        self.assertTrue(all(b <= a for a, b in zip(res.losses, res.losses[1:])))

    def test_capture_changes_nothing(self):
        """Recorded once and replayed, or issued every time: the same solve
        (to the float atomics of hvp's adjoint, which vary run to run)."""
        runs = [rowsolve.solve(self.field, self.terms,
                               rowsolve.GaussNewton(steps=3, cg_iters=20, capture=cap),
                               device=self.dev) for cap in (True, False)]
        np.testing.assert_allclose(runs[0].losses, runs[1].losses, rtol=1e-5)
        np.testing.assert_allclose(runs[0].coef.numpy(), runs[1].coef.numpy(), rtol=0,
                                   atol=1e-4 * np.abs(runs[1].coef.numpy()).max())

    def test_stop_rel(self):
        res = rowsolve.solve(self.field, self.terms,
                             rowsolve.GaussNewton(steps=40, cg_iters=8, stop_rel=1e-3,
                                                  stop_window=3), device=self.dev)
        self.assertEqual(res.diagnostics['reason'], 'stop_rel')
        self.assertLess(res.diagnostics['steps'], 40)

    def test_result_evaluates(self):
        res = rowsolve.solve(self.field, self.terms,
                             rowsolve.GaussNewton(steps=3, cg_iters=self.n_coef), device=self.dev)
        A = self.field.space
        xs = np.stack([self.rng.uniform(0.0, 1.0, 50), self.rng.uniform(0.0, 2.0, 50)], 1)
        c = res.coef.numpy().reshape(-1)
        np.testing.assert_allclose(res(xs)[:, 0], basis_matrix(self.dev, A, xs) @ c,
                                   rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(res.dx(0)(xs)[:, 0], basis_matrix(self.dev, A, xs, (0, 1)) @ c,
                                   rtol=1e-4, atol=1e-4)


class NonlinearProblems(unittest.TestCase):

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(72)
        self.field = rowsolve.Field([KV(np.linspace(0.0, 1.0, 9))], order=4, levels=1, n_ch=1)
        self.x = self.rng.uniform(0.0, 1.0, (300, 1))
        self.y = np.exp(np.sin(2 * np.pi * self.x[:, 0])) * (1 + 0.02 * self.rng.standard_normal(300))
        self.B = basis_matrix(self.dev, self.field.space, self.x)

    def reference(self, c):
        """Dense float64 Gauss–Newton on r = exp(B c) − y, to convergence."""
        for _ in range(100):
            e = np.exp(self.B @ c)
            J = e[:, None] * self.B
            step = np.linalg.lstsq(J, -(e - self.y), rcond=None)[0]
            c = c + step
            if np.abs(step).max() < 1e-12:
                break
        return c, 0.5 * np.sum((np.exp(self.B @ c) - self.y) ** 2)

    def test_against_dense_gauss_newton(self):
        term = rowsolve.Term(lambda E, p, k: [gsvk.ops.exp(E[0][0]) - p[0]], self.x, payload=self.y)
        res = rowsolve.solve(self.field, [term], rowsolve.GaussNewton(steps=15, cg_iters=8),
                             device=self.dev)
        c_ref, L_ref = self.reference(np.zeros(8))
        self.assertLess(abs(res.loss / L_ref - 1), 1e-4)
        self.assertLess(np.abs(res.coef.numpy().ravel() - c_ref).max(), 1e-3)

    def test_rejections(self):
        """exp(3E) = 1 from E = -1: the first full step (to E = 5.4)
        overshoots, Levenberg–Marquardt rejects it and raises μ, and the loss
        never rises."""
        term = rowsolve.Term(lambda E, p, k: [gsvk.ops.exp(3.0 * E[0][0]) - p[0]], self.x,
                             payload=np.ones(300))
        res = rowsolve.solve(self.field, [term], rowsolve.GaussNewton(steps=30, cg_iters=8),
                             device=self.dev, init=np.full(self.field.shape, -1.0))
        d = res.diagnostics
        self.assertGreater(d['rejected'], 0)
        self.assertTrue(all(b < a for a, b in zip(res.losses, res.losses[1:])))
        self.assertLess(res.loss, 1e-3 * res.losses[0])

    def test_unobserved_coefficients(self):
        """Data on half the domain only: the coefficients nothing observes
        have a zero diagonal; they stay at their start and nothing is NaN."""
        x = self.x[self.x[:, 0] < 0.4]
        term = rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], x, payload=np.ones(len(x)))
        res = rowsolve.solve(self.field, [term], rowsolve.GaussNewton(steps=3, cg_iters=8),
                             device=self.dev)
        c = res.coef.numpy().ravel()
        self.assertTrue(np.isfinite(c).all())
        seen = np.abs(basis_matrix(self.dev, self.field.space, x)).sum(0) > 0
        self.assertFalse(c[~seen].any())
        self.assertLess(res.loss, 1e-6)

    def test_tail_coefficient(self):
        """Data on v below 4 and one sample just past it, so the coefficient
        on [4, 8] is reached by a basis tail alone (diag(H) ~ 1e-20), beside
        v·I, whose Jacobian is 0 at v = I = 0 (in vivo's optical flow). The
        unfloored Jacobi steps ~1e9 there and LM rejects every step; the
        floored one solves."""
        field = rowsolve.Field([KV(np.linspace(0.0, 8.0, 9))], order=4, levels=1, n_ch=2)
        xv = np.concatenate([np.linspace(0.0, 3.9, 200), [4.001]])[:, None]
        xa = np.linspace(0.0, 8.0, 400)[:, None]
        terms = [rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], xv, payload=np.sin(xv[:, 0])),
                 rowsolve.Term(lambda E, p, k: [E[0][1] - 1.0], xa),
                 rowsolve.Term(lambda E, p, k: [E[0][0] * E[0][1]], xa)]

        def run(pre):
            return rowsolve.solve(field, terms, rowsolve.GaussNewton(steps=20, cg_iters=8,
                                                                     precond=pre),
                                  device=self.dev)
        self.assertEqual(run(rowsolve.Jacobi(floor=0.0)).diagnostics['accepted'], 0)
        res = run(rowsolve.Jacobi())
        self.assertLess(res.losses[1], res.losses[0])
        self.assertLess(res.loss, 0.1 * res.losses[0])
        self.assertLess(np.abs(res.coef.numpy()).max(), 10.0)


if __name__ == '__main__':
    unittest.main()
