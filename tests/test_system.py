"""The row system (docs/ROWSYSTEM.md §2): a Term's checks and weight shapes,
the RowSystem as arrays, its npz file and hash, what from_arrays refuses,
and check() compiling every pass without a device. Host only."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

import gsvk
import rowsolve
from rowsolve import Term

KV = gsvk.KnotVector


def program(fn, kinds=('basis', 'row')):
    return gsvk.Program(fn, kinds)


DATA = program(lambda E, p, k: [E[0][0] - p[0]])
PENALTY = program(lambda E, p, k: [E[0][0], E[1][0]])
WRAPPED = program(lambda r, p, k: rowsolve.losses.wrapped(r, k.m, k.tau), ('value', 'row'))


def space():
    return gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 7)).left_pad(3).right_pad(3), 4),
                       gsvk.bspline(KV(np.linspace(0, 2, 6)), 4)])


def system(rng, w_data=None, consts=None, sp=None):
    n = 300
    x = np.column_stack([rng.uniform(0, 1, n), rng.uniform(0, 2, n)])
    s = rng.uniform(-1, 1, n)
    q = np.column_stack([rng.uniform(0, 1, 200), rng.uniform(0, 2, 200)])
    data = Term('data', x, DATA, payload=s, loss=WRAPPED,
                consts=consts or {'m': 1.2, 'tau': 0.1},
                weight=rng.uniform(0.2, 1.0, (n, 1)) if w_data is None else w_data)
    pen = Term('penalty', q, PENALTY, slots=[(0, 0), (1, 1)], weight=[[1e-3, 2e-3]])
    return rowsolve.RowSystem(sp or space(), 2, [data, pen])


class Terms(unittest.TestCase):

    def test_weight_shapes(self):
        """A number is (1, 1); an (n, M) weight is kept at the smallest shape
        that holds it; anything else is refused."""
        x = np.zeros((5, 1))
        two = program(lambda E, p, k: [E[0][0], 2.0 * E[0][0]])
        self.assertEqual(Term('a', x, two, weight=0.5).weight.shape, (1, 1))
        col = np.arange(5.0)[:, None] * np.ones((1, 2))
        self.assertEqual(Term('a', x, two, weight=col).weight.shape, (5, 1))
        row = np.ones((5, 1)) * np.array([[1.0, 2.0]])
        self.assertEqual(Term('a', x, two, weight=row).weight.shape, (1, 2))
        full = np.arange(10.0).reshape(5, 2)
        self.assertEqual(Term('a', x, two, weight=full).weight.shape, (5, 2))
        for bad in (np.ones(5), np.ones((4, 1)), np.ones((5, 3)), -1.0, np.nan):
            with self.assertRaises(ValueError):
                Term('a', x, two, weight=bad)

    def test_checks(self):
        """Program kinds, payload columns, constants, reserved names, slots
        and the losses' count are checked when the term is made."""
        x = np.zeros((4, 2))
        with self.assertRaises(ValueError):                        # a loss's kinds as residual
            Term('a', x, WRAPPED, weight=1.0)
        with self.assertRaises(ValueError):                        # reads p[0], no payload
            Term('a', x, DATA, weight=1.0)
        with self.assertRaises(ValueError):                        # reads k.m, k.tau: missing
            Term('a', x, DATA, payload=np.zeros(4), loss=WRAPPED, weight=1.0)
        with self.assertRaises(ValueError):                        # a reserved constant
            Term('a', x, DATA, payload=np.zeros(4), consts={'row_weight_0': 1.0}, weight=1.0)
        with self.assertRaises(ValueError):                        # a slot on axis 2 of 2
            Term('a', x, DATA, payload=np.zeros(4), slots=[(2,)], weight=1.0)
        with self.assertRaises(ValueError):                        # E[1], one slot
            Term('a', x, PENALTY, weight=1.0)
        with self.assertRaises(ValueError):                        # 1 loss for 2 residuals
            Term('a', x, PENALTY, slots=[(), ()], loss=[WRAPPED], consts={'m': 1, 'tau': 0},
                 weight=1.0)
        with self.assertRaises(ValueError):                        # channel 2 of 2
            rowsolve.RowSystem(space(), 2, [Term('a', x, program(lambda E, p, k: [E[0][2]]),
                                                 weight=1.0)])
        with self.assertRaises(ValueError):                        # names repeat
            t = Term('a', x, DATA, payload=np.zeros(4), weight=1.0)
            rowsolve.RowSystem(space(), 1, [t, t])

    def test_read_only(self):
        t = system(np.random.default_rng(0)).terms[0]
        for a in (t.x, t.payload, t.weight):
            self.assertFalse(a.flags.writeable)


class AsData(unittest.TestCase):

    def test_round_trip(self):
        """save -> load gives the same arrays and hash; the programs survive
        by digest."""
        sys_ = system(np.random.default_rng(1))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'system.npz')
            sys_.save(path)
            back = rowsolve.RowSystem.load(path)
        self.assertEqual(back.hash(), sys_.hash())
        a, b = sys_.arrays(), back.arrays()
        self.assertEqual(set(a), set(b))
        for k in a:
            self.assertEqual(a[k].dtype, b[k].dtype, k)
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        self.assertEqual(back.terms[0].residual.digest(), DATA.digest())
        self.assertEqual(back.terms[0].losses[0].digest(), WRAPPED.digest())
        self.assertEqual(back.terms[1].slots, ((0, 0), (1, 1)))
        self.assertEqual(back.shape, sys_.shape)

    def test_hash_is_the_experiment(self):
        """Another weight, constant, space or datum is another hash; the
        same system built twice is the same."""
        h = system(np.random.default_rng(2)).hash()
        self.assertEqual(system(np.random.default_rng(2)).hash(), h)
        self.assertNotEqual(system(np.random.default_rng(3)).hash(), h)
        self.assertNotEqual(system(np.random.default_rng(2), consts={'m': 1.2, 'tau': 0.2}).hash(),
                            h)
        other = gsvk.Space([gsvk.bspline(KV(np.linspace(0, 1, 7)).left_pad(3).right_pad(3), 3),
                            gsvk.bspline(KV(np.linspace(0, 2, 6)), 4)])
        self.assertNotEqual(system(np.random.default_rng(2), sp=other).hash(), h)

    def test_refusals(self):
        a = system(np.random.default_rng(4)).arrays()
        with self.assertRaises(ValueError):
            rowsolve.RowSystem.from_arrays({**a, 'format': np.array('rowsystem/0')})
        with self.assertRaises(ValueError):
            rowsolve.RowSystem.from_arrays({**a, 'isa': np.array(99, np.int64)})
        with self.assertRaises(ValueError):
            rowsolve.RowSystem.from_arrays({**a, 'term/0/extra': np.zeros(1)})


class Check(unittest.TestCase):

    def test_check(self):
        """check() compiles every term's five passes without a device."""
        got = system(np.random.default_rng(5)).check()
        self.assertEqual(set(got), {'data', 'penalty'})
        for sizes in got.values():
            self.assertEqual(set(sizes), {'fwd', 'bwd', 'tan', 'hvp', 'diag'})
            self.assertTrue(all(n > 0 for n, _ in sizes.values()))


if __name__ == '__main__':
    unittest.main()
