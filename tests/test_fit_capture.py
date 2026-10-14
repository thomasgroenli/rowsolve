"""rowsolve.Fit in gsvk captures (moved from gsvk's tests/test_capture.py):
a block with the fit and other gsvk calls replays as issuing them again;
the replay hooks keep the fit's linearisation (a stale first hvp runs the
forwards first, a forward in the block leaves the fit linearised); the
diagonal's merge check; what a capture refuses. Device under test:
$GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import types
import unittest

import numpy as np

import gsvk
from gsvk.errors import InvalidError
from rowsolve.fit import Fit
from tests.cases import CASES, make_term
from tests.common import device_under_test, rel_err, transfer_lock_order

# One tpb applied and transposed: gsvk's identity programs (gsvk.apply until
# gsvk's CORE.md §7.4).
_A = gsvk.Gather(lambda E, k: [E[0][0]], components=1)
_AT = gsvk.Scatter(lambda d, k: {(0, 0): d[0]}, components=1)

_MOVE = gsvk.Map(lambda c, k: [0.9 * c + 0.01])


def move(p):
    _MOVE([p], [p])


TABLES = [np.array([[0, 1, 2, 3]], np.int32), np.array([[0, 1, 2]], np.int32)]


def build(dev, seed: int = 0):
    """Everything one body uses, identical for the same seed: a nonlinear
    fit (tables that are not the identity), a Map moving its primal, a 2D
    apply (concat), a sort (encode, histogram, permute) and copies."""
    rng = np.random.default_rng(seed)
    w = types.SimpleNamespace()
    term, primal, _ = make_term(dev, rng, **dict(CASES['2d_nonlinear'], tables=TABLES))
    w.term = term
    w.P = dev.tensor(primal)
    w.fit = Fit(w.P, [term])
    shape = primal.shape
    w.g, w.hv, w.hv2, w.dg = (dev.zeros(shape) for _ in range(4))
    w.v = dev.tensor(rng.standard_normal(shape).astype(np.float32))
    w.L = dev.zeros((2,))
    w.S = dev.tensor(np.array([1e-6, 0, 0, 0], np.float32))
    w.upd = gsvk.Map(lambda p, g, k: [p - k.lr * g], k='lr')
    ext, order, n = (9, 8), 4, 3000
    w.tpb = [gsvk.upload_basis(dev, rng.standard_normal((e, order, order)).astype(np.float32))
             for e in ext]
    w.x = dev.tensor(gsvk.pack_encoded(np.stack([rng.uniform(0, e, n) for e in ext], 1)))
    w.pa = dev.tensor(rng.standard_normal((*ext, 2)).astype(np.float32))
    w.pb = dev.zeros((*ext, 2))
    w.da = dev.zeros((n, 2))
    w.axes = [gsvk.upload_axis(dev, np.linspace(0, 1, 9).astype(np.float32)) for _ in range(2)]
    w.xw = dev.tensor(rng.uniform(0, 1, (n, 2)).astype(np.float32))
    w.xe = dev.zeros((n, 2), gsvk.ENCODED)
    w.xs = dev.zeros((n, 2), gsvk.ENCODED)
    w.si = dev.zeros((n,), np.int32)
    w.bo = dev.zeros((gsvk.bucket_count(w.axes) + 1,), np.int32)
    w.c = dev.zeros((n, 2))
    return w


def body(w):
    w.fit.gradient(w.g, accumulate=False)
    w.fit.hvp(w.v, w.hv, accumulate=False)
    w.fit.diagonal(w.dg, accumulate=False)
    w.fit.loss(w.L)
    w.upd([w.P], [w.P, w.g], k=w.S, at={'lr': 0})          # the primal moves:
    w.fit.hvp(w.v, w.hv2, accumulate=False)                # relinearises in the block
    _A([w.tpb], w.x, w.pa, [w.da], masked='keep')
    _AT([w.tpb], w.x, w.pb, ins=[w.da], accumulate=False)
    gsvk.encode(w.axes, w.xw, w.xe)
    gsvk.histogram(w.axes, w.xe, w.si, w.bo)
    gsvk.permute(w.xe, w.xs, w.si)
    w.c.zero()
    w.c.copy_(w.da)


FLOATS = ('P', 'g', 'hv', 'hv2', 'dg', 'L', 'pb', 'da', 'c')


class CaptureReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def assert_same(self, a, b, what=''):
        """b (captured) against a (issued): floats to the atomics' order,
        the sort's buckets exactly, versions exactly."""
        for name in FLOATS:
            ga, gb = getattr(a, name).numpy(), getattr(b, name).numpy()
            self.assertLess(rel_err(gb, ga), 2e-5, f'{what}{name}')
        np.testing.assert_array_equal(b.xe.numpy(), a.xe.numpy())
        bo = a.bo.numpy()
        np.testing.assert_array_equal(b.bo.numpy(), bo)
        sa, sb = a.si.numpy(), b.si.numpy()
        for lo, hi in zip(bo[:-1], bo[1:]):                # order within a bucket is free
            np.testing.assert_array_equal(np.sort(sb[lo:hi]), np.sort(sa[lo:hi]))
        for name in vars(a):
            ta, tb = getattr(a, name), getattr(b, name)
            if isinstance(ta, gsvk.Tensor):
                self.assertEqual(tb.version - b.v0[name], ta.version - a.v0[name],
                                 f'{what}{name}.version')
        self.assertEqual(b.fit._lin == b.fit._lin_state(), a.fit._lin == a.fit._lin_state())

    @staticmethod
    def versions(w):
        w.v0 = {n: t.version for n, t in vars(w).items() if isinstance(t, gsvk.Tensor)}

    def test_replay_is_reissue(self):
        """Every capturable op in one block: run at the exit and replayed
        twice, as the same calls issued three times."""
        a, b = build(self.dev), build(self.dev)
        self.versions(a)
        self.versions(b)
        for _ in range(3):
            body(a)
        with self.dev.capture() as cg:
            body(b)
        self.assertGreaterEqual(cg.n_ops, 13)
        cg.replay()
        cg.replay()
        self.assert_same(a, b)

    def test_stale_at_replay(self):
        """The block's first hvp took the saved state as current; the primal
        moved before the replay (outside), so the replay runs the
        forwards first, as an issued hvp would."""
        a, b = build(self.dev, 1), build(self.dev, 1)
        for w in (a, b):
            w.fit.gradient(w.g, accumulate=False)
        a.fit.hvp(a.v, a.hv, accumulate=False)
        with self.dev.capture() as cg:
            b.fit.hvp(b.v, b.hv, accumulate=False)
        for w in (a, b):
            move(w.P)
            w.fit.set_consts(0, a=0.9)
        a.fit.hvp(a.v, a.hv, accumulate=False)
        cg.replay()
        self.assertLess(rel_err(b.hv.numpy(), a.hv.numpy()), 2e-5)
        self.assertEqual(b.fit._lin, b.fit._lin_state())

    def test_diagonal_tables_changed(self):
        """A table change that would pick another diagonal pipeline makes the
        replay raise; one that would not is read and passes."""
        dev = self.dev
        w = build(dev, 5)
        with dev.capture() as cg:
            w.fit.diagonal(w.dg, accumulate=False)
        tb = w.term.tpbs[0][0].table
        tb.write(np.array([[1, 2, 3, 0]], np.int32))       # still no two taps alike
        cg.replay()
        tb.write(np.array([[0, 1, 1, 2]], np.int32))       # two taps on one coefficient
        with self.assertRaisesRegex(InvalidError, 'share a coefficient'):
            cg.replay()

    def test_refused(self):
        dev = self.dev
        w = build(dev, 6)
        refused = [
            (lambda: w.g.numpy(), 'host transfer'),
            (lambda: w.g.write(np.zeros(w.g.shape, np.float32)), 'host transfer'),
            (lambda: w.fit.residuals(), 'host transfer'),
            (lambda: w.fit.loss(), 'pass out='),
            (lambda: w.fit.set_consts(0, a=0.1), 'host transfer'),
            (lambda: gsvk.order_stats(w.tpb, w.x, w.pa.shape, [64]), 'host transfer'),
            (lambda: dev.capture().__enter__(), 'do not nest'),
        ]
        for f, msg in refused:
            with self.assertRaisesRegex(InvalidError, msg):
                with dev.capture():
                    f()
        with dev.capture() as cg:
            w.fit.gradient(w.g)
            with self.assertRaisesRegex(InvalidError, 'inside its own block'):
                cg.replay()
        with self.assertRaisesRegex(InvalidError, 'the block raised'):
            cg2 = dev.capture()
            try:
                with cg2:
                    w.fit.gradient(w.g)
                    raise KeyError('x')
            except KeyError:
                pass
            cg2.replay()
        with self.assertRaisesRegex(InvalidError, 'records one block'):
            with cg:
                pass

    def test_no_transfer_under_device_lock(self):
        """Capturing and replaying start no Device transfer under the device
        lock (tests/common.py transfer_lock_order)."""
        dev = self.dev
        w = build(dev, 7)
        bad = []
        with transfer_lock_order(dev, bad):
            with dev.capture() as cg:
                body(w)
            w.term.tpbs[0][0].table.write(np.array([[1, 2, 3, 0]], np.int32))
            move(w.P)
            cg.replay()
        self.assertEqual(bad, [], '\n'.join(bad))


if __name__ == '__main__':
    unittest.main()
