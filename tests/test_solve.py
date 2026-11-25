"""The solve (docs/ROWSYSTEM.md §3): one stage against dense float64
references, the stop rules, the solution's queries, and the ladder (knot
removal, nesting, coarse to fine). Device under test: $GSVK_TEST_DEVICE
(default 0)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
import rowsolve
from rowsolve.solve import _coarser_kv, _solve, ladder
from tests.common import device_under_test

KV = gsvk.KnotVector
DATA = gsvk.Program(lambda E, p, k: [E[0][0] - p[0]], ('basis', 'row'))


def basis_matrix(dev, space, x, deriv=None):
    """(n, n_coef): every basis function (or a derivative) at x, on the GPU:
    one unit coefficient vector per channel."""
    n_coef = math.prod(space.shape)
    eye = np.eye(n_coef, dtype=np.float32).reshape(*space.shape, n_coef)
    s = space if deriv is None else space.dx(*deriv)
    X = dev.tensor(np.asarray(x, np.float32))
    return ((X @ s) @ dev.tensor(eye)).numpy().astype(np.float64)


def cell_points(space, k, rng):
    """k uniform points in every finite cell of the space."""
    axes = []
    for s in space:
        b = np.unique(np.asarray(s.kv.base)[np.isfinite(s.kv.base)])
        axes.append((b[:-1], b[1:]))
    cells = np.stack(np.meshgrid(*[np.arange(len(lo)) for lo, _ in axes], indexing='ij'),
                     -1).reshape(-1, len(axes))
    cells = np.repeat(cells, k, 0)
    return np.stack([lo[c] + (hi[c] - lo[c]) * rng.uniform(0, 1, len(c))
                     for (lo, hi), c in zip(axes, cells.T)], 1)


class LinearProblems(unittest.TestCase):
    """Data plus a second-derivative penalty: one linear least-squares
    problem, against numpy's lstsq."""

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(71)
        self.space = gsvk.Space([gsvk.bspline(KV(np.linspace(0.0, 1.0, 7)).left_pad(3)
                                              .right_pad(3), 4),
                                 gsvk.bspline(KV(np.linspace(0.0, 2.0, 6)), 4)])
        n = 600
        self.x = np.stack([self.rng.uniform(0.0, 1.0, n), self.rng.uniform(0.0, 2.0, n)], 1)
        self.y = np.sin(3 * self.x[:, 0]) * np.cos(np.pi * self.x[:, 1]) \
            + 0.05 * self.rng.standard_normal(n)
        self.q = cell_points(self.space, 2, self.rng)
        lam = 1e-3
        pen = gsvk.Program(lambda E, p, k: [E[0][0], E[1][0]], ('basis', 'row'))
        self.system = rowsolve.RowSystem(self.space, 1, [
            rowsolve.Term('data', self.x, DATA, payload=self.y, weight=1.0),
            rowsolve.Term('curvature', self.q, pen, slots=[(0, 0), (1, 1)], weight=lam / 2)])
        A = self.space
        J = np.vstack([basis_matrix(self.dev, A, self.x),
                       math.sqrt(lam / 2) * basis_matrix(self.dev, A, self.q, (0, 2)),
                       math.sqrt(lam / 2) * basis_matrix(self.dev, A, self.q, (1, 2))])
        b = np.concatenate([self.y, np.zeros(2 * len(self.q))])
        self.c_ref = np.linalg.lstsq(J, b, rcond=None)[0]
        self.L_ref = 0.5 * np.sum((J @ self.c_ref - b) ** 2)
        self.n_coef = J.shape[1]

    def test_against_lstsq(self):
        sol = rowsolve.solve(self.system, self.dev, budget=[(4, self.n_coef)])
        self.assertLess(abs(sol.loss / self.L_ref - 1), 1e-4)
        c = sol.coefficients().ravel()
        self.assertLess(np.abs(c - self.c_ref).max() / np.abs(self.c_ref).max(), 2e-3)
        L = sol.diagnostics['stages'][0]['losses']
        self.assertTrue(all(b <= a for a, b in zip(L, L[1:])))

    def test_ladder_reaches_it(self):
        """Coarse to fine over two stages reaches the same minimum; the
        stages run coarsest first."""
        sol = rowsolve.solve(self.system, self.dev, budget=[(4, 40), (4, self.n_coef)])
        shapes = [d['shape'] for d in sol.diagnostics['stages']]
        self.assertEqual(shapes[-1], self.space.shape)
        self.assertLess(math.prod(shapes[0]), math.prod(shapes[1]))
        self.assertLess(abs(sol.loss / self.L_ref - 1), 1e-4)

    def test_capture_changes_nothing(self):
        """Recorded once and replayed, or issued every time: the same solve
        (to the float atomics of hvp's adjoint, which vary run to run)."""
        runs = [_solve(self.system, self.dev, [(3, 20)], None, capture=cap) for cap in (True, False)]
        np.testing.assert_allclose(runs[0].diagnostics['stages'][0]['losses'],
                                   runs[1].diagnostics['stages'][0]['losses'], rtol=1e-5)
        c0, c1 = runs[0].coefficients(), runs[1].coefficients()
        np.testing.assert_allclose(c0, c1, rtol=0, atol=1e-4 * np.abs(c1).max())

    def test_stop_rel(self):
        sol = rowsolve.solve(self.system, self.dev, budget=[(40, 8)],
                             stop=rowsolve.Stop(rel=1e-3, window=3))
        d = sol.diagnostics['stages'][0]
        self.assertEqual(d['reason'], 'stop_rel')
        self.assertLess(d['steps'], 40)

    def test_queries(self):
        """solution(x) is x @ A @ c at positions; solution.grid the same on a
        tensor grid."""
        sol = rowsolve.solve(self.system, self.dev, budget=[(3, self.n_coef)])
        xs = np.stack([self.rng.uniform(0.0, 1.0, 50), self.rng.uniform(0.0, 2.0, 50)], 1)
        c = sol.coefficients().reshape(-1)
        np.testing.assert_allclose(sol(xs)[:, 0], basis_matrix(self.dev, self.space, xs) @ c,
                                   rtol=1e-4, atol=1e-5)
        gx, gy = np.linspace(0.05, 0.95, 7), np.linspace(0.1, 1.9, 5)
        G = sol.grid(gx, gy)
        self.assertEqual(G.shape, (7, 5, 1))
        mx, my = np.meshgrid(gx, gy, indexing='ij')
        np.testing.assert_array_equal(G[..., 0], sol(np.stack([mx.ravel(), my.ravel()], 1))
                                      [:, 0].reshape(7, 5))


class NonlinearProblems(unittest.TestCase):

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(72)
        self.space = gsvk.Space([gsvk.bspline(KV(np.linspace(0.0, 1.0, 9)), 4)])
        self.x = self.rng.uniform(0.0, 1.0, (300, 1))
        self.y = np.exp(np.sin(2 * np.pi * self.x[:, 0])) * (1 + 0.02 * self.rng.standard_normal(300))
        self.B = basis_matrix(self.dev, self.space, self.x)

    def one(self, prog, x, payload, n_ch=1, budget=((15, 8),)):
        system = rowsolve.RowSystem(self.space, n_ch, [rowsolve.Term('t', x, prog, payload=payload,
                                                                     weight=1.0)])
        return rowsolve.solve(system, self.dev, budget=list(budget))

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
        sol = self.one(gsvk.Program(lambda E, p, k: [gsvk.ops.exp(E[0][0]) - p[0]],
                                    ('basis', 'row')), self.x, self.y)
        c_ref, L_ref = self.reference(np.zeros(8))
        self.assertLess(abs(sol.loss / L_ref - 1), 1e-4)
        self.assertLess(np.abs(sol.coefficients().ravel() - c_ref).max(), 1e-3)

    def test_rejections(self):
        """exp(3(E - 1)) = 1 from E = 0: the first full step overshoots,
        Levenberg–Marquardt rejects it and raises μ, and the loss never
        rises."""
        sol = self.one(gsvk.Program(lambda E, p, k: [gsvk.ops.exp(3.0 * (E[0][0] - 1.0)) - p[0]],
                                    ('basis', 'row')), self.x, np.ones(300), budget=[(30, 8)])
        d = sol.diagnostics['stages'][0]
        self.assertGreater(d['rejected'], 0)
        L = d['losses']
        self.assertTrue(all(b < a for a, b in zip(L, L[1:])))
        self.assertLess(sol.loss, 1e-3 * L[0])

    def test_unobserved_coefficients(self):
        """Data on half the domain only: the coefficients nothing observes
        have a zero diagonal; they stay at 0 and nothing is NaN."""
        x = self.x[self.x[:, 0] < 0.4]
        sol = self.one(DATA, x, np.ones(len(x)), budget=[(3, 8)])
        c = sol.coefficients().ravel()
        self.assertTrue(np.isfinite(c).all())
        seen = np.abs(basis_matrix(self.dev, self.space, x)).sum(0) > 0
        self.assertFalse(c[~seen].any())
        self.assertLess(sol.loss, 1e-6)

    def test_tail_coefficient(self):
        """Data on v below 4 and one sample just past it, so the coefficient
        on [4, 8] is reached by a basis tail alone (diag(H) ~ 1e-20), beside
        v·I, whose Jacobian is 0 at v = I = 0. Jacobi's floor bounds the
        step there: the solve converges and nothing runs away."""
        space = gsvk.Space([gsvk.bspline(KV(np.linspace(0.0, 8.0, 9)), 4)])
        xv = np.concatenate([np.linspace(0.0, 3.9, 200), [4.001]])[:, None]
        xa = np.linspace(0.0, 8.0, 400)[:, None]
        P = lambda f: gsvk.Program(f, ('basis', 'row'))                    # noqa: E731
        system = rowsolve.RowSystem(space, 2, [
            rowsolve.Term('v', xv, DATA, payload=np.sin(xv[:, 0]), weight=1.0),
            rowsolve.Term('I', xa, P(lambda E, p, k: [E[0][1] - 1.0]), weight=1.0),
            rowsolve.Term('vI', xa, P(lambda E, p, k: [E[0][0] * E[0][1]]), weight=1.0)])
        sol = rowsolve.solve(system, self.dev, budget=[(20, 8)])
        L = sol.diagnostics['stages'][0]['losses']
        self.assertLess(L[1], L[0])
        self.assertLess(sol.loss, 0.1 * L[0])
        self.assertLess(np.abs(sol.coefficients()).max(), 10.0)


class Ladder(unittest.TestCase):

    def test_knot_removal(self):
        """Every other knot, the ends, pads and ghosts kept; a vector that
        cannot halve keeps its last knot; below two intervals, None."""
        clamped = KV(np.linspace(0, 1, 9)).left_pad(3).right_pad(3)
        self.assertEqual(list(_coarser_kv(clamped).base),
                         [0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4)
        odd = KV(np.linspace(0, 1, 6))
        np.testing.assert_allclose(_coarser_kv(odd).base, [0.0, 0.4, 0.8, 1.0])
        ghost = KV(np.linspace(0, 4, 5)).left_pad(1).right_pad_inf(1)
        self.assertEqual(list(_coarser_kv(ghost).base), [0.0, 0.0, 2.0, 4.0, np.inf])
        self.assertIsNone(_coarser_kv(KV([0.0, 1.0])))

    def test_nested(self):
        """Each stage's space lies in the next: the prolongation exists and
        reproduces a coarse spline on the fine space."""
        dev = device_under_test()
        space = gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 13)).left_pad(3).right_pad(3), 4),
                            gsvk.bspline(KV(np.linspace(0, 2, 17)), 4),
                            gsvk.bspline(KV(np.linspace(0, 1, 9)).left_pad(1).right_pad_inf(1), 2)])
        stages = ladder(space, 4)
        self.assertEqual(len(stages), 4)
        self.assertIs(stages[-1], space)
        rng = np.random.default_rng(3)
        x = np.column_stack([rng.uniform(0, 1, 200), rng.uniform(0, 2, 200), rng.uniform(0, 1, 200)])
        X = dev.tensor(x.astype(np.float32))
        for a, b in zip(stages, stages[1:]):
            c = dev.tensor(rng.standard_normal(a.shape + (1,)).astype(np.float32))
            f = dev.zeros(b.shape + (1,))
            gsvk.prolongation(a, b).apply(c, f, accumulate=False)
            np.testing.assert_allclose(((X @ b) @ f).numpy(), ((X @ a) @ c).numpy(),
                                       rtol=1e-4, atol=1e-4)

    def test_depth(self):
        """The ladder stops where no axis can coarsen; a budget deeper than
        that is refused."""
        space = gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 5)), 4)])
        stages = ladder(space, 6)
        self.assertLess(len(stages), 6)
        self.assertTrue(all(s.shape[0] >= 4 for s in stages))
        system = rowsolve.RowSystem(space, 1, [rowsolve.Term('d', np.full((3, 1), 0.5), DATA,
                                                             payload=np.zeros(3), weight=1.0)])
        with self.assertRaises(ValueError):
            rowsolve.solve(system, device_under_test(), budget=[(1, 1)] * 6)


if __name__ == '__main__':
    unittest.main()
