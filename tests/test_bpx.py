"""The BPX preconditioner (DESIGN.md §4)."""

from __future__ import annotations

import importlib
import math
import unittest

import numpy as np

import gsvk
import rowsolve
from tests.common import device_under_test
from tests.test_solve import basis_matrix

KV = gsvk.KnotVector
solve_module = importlib.import_module('rowsolve.solve')


def stiff_problem(rng, field, lam, n=300):
    """Data on n random points plus λ Σ (f_xx² + f_yy²) on two samples per
    cell: smooth modes only the data constrain, stiff modes the penalty."""
    x = rng.uniform(0.0, 1.0, (n, 2))
    y = np.sin(3 * x[:, 0]) * np.cos(2 * x[:, 1]) + 0.05 * rng.standard_normal(n)
    q = rowsolve.cell_samples(field, k=2, seed=1)
    w = math.sqrt(lam / 2)
    return x, y, q, [
        rowsolve.Term(lambda E, p, k: [E[0][0] - p[0]], x, payload=y),
        rowsolve.Term(lambda E, p, k: [k.w * E[0][0], k.w * E[1][0]], q, jet=[(0, 0), (1, 1)],
                      consts={'w': w})]


class Formula(unittest.TestCase):

    def test_apply_against_host(self):
        """z = Σ_l P_l (P_lᵀ r) / (d_l + 0.01 max d_l), with P_l dense
        Kronecker products and d_l from dense Jacobians."""
        dev = device_under_test()
        rng = np.random.default_rng(81)
        field = rowsolve.Field([KV(np.linspace(0, 1, 5)), KV(np.linspace(0, 1, 5)).left_pad(3).right_pad(3)],
                               order=4, levels=3, n_ch=1)
        x, y, q, terms = stiff_problem(rng, field, 1e-3, n=200)
        state = rowsolve.BPX().setup(field, terms, dev, solve_module._Programs.get())
        fine = field.levels[-1]
        r = rng.standard_normal(field.shape)
        R, Z = dev.tensor(r.astype(np.float32)), dev.zeros(field.shape)
        state.apply(R, Z)
        w = math.sqrt(1e-3 / 2)
        want = np.zeros(r.size)
        for space in field.levels:
            J = np.vstack([basis_matrix(dev, space, x), w * basis_matrix(dev, space, q, (0, 2)),
                           w * basis_matrix(dev, space, q, (1, 2))])
            d = (J ** 2).sum(0)
            inv = 1.0 / (d + 0.01 * d.max())
            if space is fine:
                want += inv * r.ravel()
            else:
                P = np.kron(*[m.dense() for m in gsvk.prolongation(space, fine).mats])
                want += P @ (inv * (P.T @ r.ravel()))
        np.testing.assert_allclose(Z.numpy().ravel(), want, rtol=1e-4, atol=1e-5 * np.abs(want).max())


class Solves(unittest.TestCase):

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(82)
        kv = KV(np.linspace(0, 1, 9))
        self.field = rowsolve.Field([kv, kv], order=4, levels=4, n_ch=1)        # 64²

    def gaps(self, terms, pre, steps, cg_iters, ref):
        L = rowsolve.solve(self.field, terms, rowsolve.GaussNewton(
            steps=steps, cg_iters=cg_iters, mu=1e-6, precond=pre), device=self.dev).losses
        return [(v - ref) / (L[0] - ref) for v in L]

    def test_beats_jacobi(self):
        """A penalty-dominated fit: three steps of 24 CG iterations reach the
        optimum with BPX; Jacobi leaves most of the gap."""
        _, _, _, terms = stiff_problem(self.rng, self.field, 1e-4)
        ref = min(rowsolve.solve(self.field, terms, rowsolve.GaussNewton(
            steps=30, cg_iters=200, mu=1e-6, precond=rowsolve.BPX()), device=self.dev).losses)
        bpx = self.gaps(terms, rowsolve.BPX(), 3, 24, ref)
        jac = self.gaps(terms, rowsolve.Jacobi(), 3, 24, ref)
        self.assertLess(bpx[-1], 1e-3)
        self.assertGreater(jac[-1], 0.5)

    def test_capture_changes_nothing(self):
        _, _, _, terms = stiff_problem(self.rng, self.field, 1e-4)
        runs = [rowsolve.solve(self.field, terms, rowsolve.GaussNewton(
            steps=2, cg_iters=12, precond=rowsolve.BPX(), capture=cap), device=self.dev)
            for cap in (True, False)]
        np.testing.assert_allclose(runs[0].losses, runs[1].losses, rtol=1e-5)

    def test_non_nested_top(self):
        """An I-spline unknown with B-spline levels on the same knots (the
        transfers compose a pruned projection): BPX reaches the optimum
        Jacobi is far from."""
        kv = KV(np.linspace(0, 1, 9))
        top = gsvk.Space([gsvk.ispline(kv.refine(3), 4), gsvk.ispline(kv.refine(3), 4)])
        field = rowsolve.Field([kv, kv], order=4, levels=4, n_ch=1, top=top)
        _, _, _, terms = stiff_problem(self.rng, field, 1e-4)
        ref = min(rowsolve.solve(field, terms, rowsolve.GaussNewton(
            steps=30, cg_iters=200, mu=1e-6, precond=rowsolve.BPX()), device=self.dev).losses)
        L = rowsolve.solve(field, terms, rowsolve.GaussNewton(
            steps=4, cg_iters=24, mu=1e-6, precond=rowsolve.BPX()), device=self.dev).losses
        J = rowsolve.solve(field, terms, rowsolve.GaussNewton(
            steps=4, cg_iters=24, mu=1e-6, precond=rowsolve.Jacobi()), device=self.dev).losses
        self.assertLess((L[-1] - ref) / (L[0] - ref), 1e-2)
        self.assertGreater((J[-1] - ref) / (J[0] - ref), 0.3)


if __name__ == '__main__':
    unittest.main()
