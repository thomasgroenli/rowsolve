"""Field, Term and cell_samples (DESIGN.md §2)."""

from __future__ import annotations

import math
import unittest

import numpy as np

import gsvk
from gsvk import reference as ref
import rowsolve
from tests.common import device_under_test

KV = gsvk.KnotVector


class Fields(unittest.TestCase):

    def test_levels(self):
        kvs = [KV(np.linspace(0.0, 1.0, 5)), KV(np.linspace(-1.0, 2.0, 4)).left_pad(3).right_pad(3)]
        f = rowsolve.Field(kvs, order=[4, 3], levels=3, n_ch=2)
        self.assertEqual(len(f.levels), 3)
        self.assertEqual([s.shape for s in f.levels], [(4, 9), (8, 12), (16, 18)])
        self.assertEqual(f.shape, (16, 18, 2))
        self.assertEqual([s.order for s in f.levels[-1]], [4, 3])
        for a, b in zip(f.levels[:-1], f.levels[1:]):
            gsvk.prolongation(a, b)                     # nested: does not raise
        self.assertIs(f.space, f.levels[-1])

    def test_spaces_and_top(self):
        kv = KV(np.linspace(0.0, 1.0, 9))
        levels = [gsvk.Space([gsvk.bspline(kv, 4)]), gsvk.Space([gsvk.bspline(kv.refine(), 4)])]
        top = gsvk.Space([gsvk.ispline(kv.refine(), 4)])
        f = rowsolve.Field(spaces=levels, n_ch=3, top=top)
        self.assertIs(f.space, top)
        self.assertEqual(f.shape, (16, 3))
        with self.assertRaises(ValueError):
            rowsolve.Field(spaces=levels, top=gsvk.Space([gsvk.ispline(kv.right_pad_inf(1), 4)]))

    def test_validation(self):
        kv = KV(np.linspace(0.0, 1.0, 5))
        for kw in ({}, {'kvs': [kv], 'spaces': [gsvk.Space([gsvk.bspline(kv, 2)])]},
                   {'kvs': [kv], 'n_ch': 0}, {'kvs': [kv], 'levels': 0},
                   {'kvs': [kv, kv], 'order': [4]}):
            with self.subTest(**{k: str(v)[:20] for k, v in kw.items()}), \
                    self.assertRaises(ValueError):
                rowsolve.Field(**kw)


class Terms(unittest.TestCase):

    def setUp(self):
        self.dev = device_under_test()
        self.rng = np.random.default_rng(61)
        kx = KV(np.sort(self.rng.uniform(0.0, 4.0, 7)))
        ky = KV(np.linspace(-1.0, 1.0, 6)).left_pad(3).right_pad(3)
        self.field = rowsolve.Field([kx, ky], order=4, levels=2, n_ch=2)

    def test_bound_residuals(self):
        """A bound term's residuals are its program on the spline's jet,
        evaluated independently through x @ A @ c."""
        dev, field = self.dev, self.field
        A = field.space
        n = 500
        x = np.stack([self.rng.uniform(-1.0, 5.0, n), self.rng.uniform(-1.0, 1.0, n)], 1)
        pay = self.rng.standard_normal((n, 1))
        term = rowsolve.Term(lambda E, p, k: [E[0][0] - p[0], k.w * E[1][1], E[2][0] * E[0][1]],
                             x, jet=[(), (0,), (1, 1)], payload=pay, consts={'w': 3.0})
        coef = self.rng.standard_normal(field.shape).astype(np.float32)
        C = dev.tensor(coef)
        perm = term.order(A, dev)
        fit = gsvk.Fit(C, [term.bind(A, dev, perm)])
        got = fit.residuals()[0]
        X = dev.tensor(x[perm].astype(np.float32))
        M = X @ A
        val = (M @ C).numpy()
        d0 = (M.dx(0) @ C).numpy()
        d11 = (M.dx(1, 2) @ C).numpy()
        want = np.stack([val[:, 0] - pay[perm, 0], 3.0 * d0[:, 1], d11[:, 0] * val[:, 1]], 1)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4 * np.abs(want).max())

    def test_order_is_by_cell(self):
        dev, A = self.dev, self.field.space
        x = np.stack([self.rng.uniform(0.0, 4.0, 300), self.rng.uniform(-1.0, 1.0, 300)], 1)
        term = rowsolve.Term(lambda E, p, k: [E[0][0]], x)
        perm = term.order(A, dev)
        self.assertEqual(sorted(perm.tolist()), list(range(300)))
        self.assertIs(term.order(A, dev), perm)          # once per device and space
        axes, _ = A.on(dev)
        enc = dev.empty((300, 2), gsvk.ENCODED)
        gsvk.encode(axes, dev.tensor(x[perm].astype(np.float32)), enc)
        keys = ref.bucket_keys([np.asarray(s.kv.base) for s in A], enc.numpy())
        self.assertTrue((np.diff(keys) >= 0).all())

    def test_validation(self):
        x = np.zeros((4, 2))
        for kw in ({'x': np.zeros(4)}, {'x': x, 'jet': [(2,)]}, {'x': x, 'jet': []},
                   {'x': x, 'payload': np.zeros((3, 1))}):
            with self.subTest(**{k: str(v)[:20] for k, v in kw.items()}), \
                    self.assertRaises(ValueError):
                rowsolve.Term(lambda E, p, k: [E[0][0]], **kw)


class CellSamples(unittest.TestCase):

    def test_latin_hypercube_per_cell(self):
        kx = KV(np.array([0.0, 0.5, 2.0, 3.0]))
        ky = KV(np.array([-1.0, 0.0, 1.0])).left_pad(2).left_pad_inf(1).right_pad_inf(1)
        field = rowsolve.Field([kx, ky], order=3, levels=1)
        for k in (1, 3):
            x = rowsolve.cell_samples(field, k=k, seed=4)
            self.assertEqual(x.shape, (3 * 2 * k, 2))
            cells = x.reshape(3, 2, k, 2)
            for i, (a, b) in enumerate([(0.0, 0.5), (0.5, 2.0), (2.0, 3.0)]):
                for j, (c, d) in enumerate([(-1.0, 0.0), (0.0, 1.0)]):
                    pts = cells[i, j]
                    self.assertTrue(((pts[:, 0] >= a) & (pts[:, 0] < b)).all())
                    self.assertTrue(((pts[:, 1] >= c) & (pts[:, 1] < d)).all())
                    for dim, (lo, hi) in ((0, (a, b)), (1, (c, d))):
                        strata = np.floor((pts[:, dim] - lo) / (hi - lo) * k)
                        self.assertEqual(len(set(strata)), k)
        np.testing.assert_array_equal(rowsolve.cell_samples(field, 2, seed=1),
                                      rowsolve.cell_samples(field, 2, seed=1))
        sub = rowsolve.cell_samples(field, k=2, seed=4, cells=[[2, 1], [0, 0]])
        self.assertEqual(sub.shape, (4, 2))
        self.assertTrue(((sub[:2, 0] >= 2.0) & (sub[:2, 0] < 3.0)).all())
        self.assertTrue(((sub[:2, 1] >= 0.0) & (sub[:2, 1] < 1.0)).all())
        self.assertTrue(((sub[2:, 0] >= 0.0) & (sub[2:, 0] < 0.5)).all())
        with self.assertRaises(ValueError):
            rowsolve.cell_samples(field, 1, cells=[[3, 0]])
        with self.assertRaises(ValueError):
            rowsolve.cell_samples(field, 0)


if __name__ == '__main__':
    unittest.main()
