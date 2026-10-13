"""rowsolve.Fit (moved from gsvk.fit): every pass against the float64
oracle (tests/oracle.py), NaN semantics, several terms, the linearisation,
the diagonal's merging, the lock order and validation. Device under test:
$GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import gc
import unittest
import zlib

import numpy as np

import gsvk
from gsvk import ops
from gsvk.errors import InvalidError, NdimError, ShapeError
from rowsolve.fit import Fit, Term
from tests.cases import CASES, make_term
from tests.common import device_under_test, rel_err, transfer_lock_order
from tests.oracle import fit_term

TOL = 5e-6
_MOVE = gsvk.Map(lambda c, k: [0.9 * c + 0.01])


def move(p):
    """Move a primal on the GPU (a write a fit sees through its version)."""
    _MOVE([p], [p])


def oracle(o, primal, v=None, diagonal=False, loss=None):
    coefs, strides, tabs, x, program, pay, consts = o
    return fit_term(coefs, strides, tabs, x, primal, program, pay, consts, v=v,
                    diagonal=diagonal, loss=loss)


class FitOracle(unittest.TestCase):
    """Residuals, gradient, hvp, diagonal and loss against the float64 oracle."""

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def run_case(self, name, **kw):
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        cfg = {**CASES[name], **kw}
        tol = cfg.pop('tol', TOL)
        loss_tol = 1e-6 if tol == TOL else tol           # exact arithmetic: double-float sum
        term, primal, o = make_term(self.dev, rng, **cfg)
        v = rng.standard_normal(primal.shape).astype(np.float32)
        want = oracle(o, primal, v, diagonal=True)
        fit = Fit(self.dev.tensor(primal), [term])
        r = fit.residuals()[0]
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        h = fit.hvp(self.dev.tensor(v), self.dev.zeros(primal.shape), accumulate=False).numpy()
        dg = fit.diagonal(self.dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(r, want['residuals']), tol)
        self.assertLess(rel_err(g, want['gradient']), tol)
        self.assertLess(rel_err(h, want['hvp']), tol)
        self.assertLess(rel_err(dg, want['diagonal']), tol)
        self.assertTrue((dg >= 0).all())
        self.assertLess(abs(fit.loss() / (0.5 * np.nansum(np.square(want['residuals']))) - 1),
                        loss_tol)
        return fit, want

    def test_cases(self):
        for name in CASES:
            with self.subTest(name):
                self.run_case(name)

    def test_nan_semantics(self):
        """min / max / sign / where with a NaN operand give the oracle's
        result on the GPU: NaN propagates through min, max and sign, and a
        comparison with NaN is false. The fit modules run IEEE-exact
        (SignedZeroInfNanPreserve); without it NVIDIA folds the comparisons
        into its min instruction, which drops the NaN."""
        def prog(E, p, k):
            x = E[0][0]
            return [ops.min(x, p[0]), ops.min(p[0], x), ops.max(x, p[0]), ops.max(p[0], x),
                    ops.sign(p[0]) + x, ops.where(p[0] > x, 1.0, 2.0) + x,
                    ops.where(p[0] <= x, 1.0, 2.0) + x]
        rng = np.random.default_rng(5)
        term, primal, o = make_term(self.dev, rng, extents=(8,), orders=(3,), C=1, n=300,
                                    variants=[[0]], program=prog, P=1)
        pay = o[5].copy()
        pay[::5, 0] = np.nan
        term.payload.write(pay)
        want = oracle(o[:5] + (pay,) + o[6:], primal)['residuals']
        got = Fit(self.dev.tensor(primal), [term]).residuals()[0]
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        ok = ~np.isnan(want)
        np.testing.assert_allclose(got[ok], want[ok], rtol=1e-5, atol=1e-6)

    def test_where_drops_a_product_gpu(self):
        """On the GPU: a product in the dropped branch of a where or min with
        an inf factor leaves the gradient, hvp and diagonal finite
        and equal to the oracle's."""
        prog = lambda E, p, k: [ops.where(p[1] > 0.0, E[0][0] * p[0], E[0][0]) - 0.5,
                                ops.min(1.0, abs(E[0][0]) * p[0])]
        rng = np.random.default_rng(8)
        term, primal, o = make_term(self.dev, rng, extents=(8,), orders=(3,), C=1, n=300,
                                    variants=[[0]], program=prog, P=2)
        pay = o[5].copy()
        pay[pay[:, 1] <= 0, 0] = np.inf
        term.payload.write(pay)
        v = rng.standard_normal(primal.shape).astype(np.float32)
        want = oracle(o[:5] + (pay,) + o[6:], primal, v, diagonal=True)
        fit = Fit(self.dev.tensor(primal), [term])
        z = lambda: self.dev.zeros(primal.shape)
        got = {'gradient': fit.gradient(z(), accumulate=False).numpy(),
               'hvp': fit.hvp(self.dev.tensor(v), z(), accumulate=False).numpy(),
               'diagonal': fit.diagonal(z(), accumulate=False).numpy()}
        for name, g in got.items():
            self.assertTrue(np.isfinite(want[name]).all(), name)
            self.assertLess(rel_err(g, want[name]), TOL, name)

    def test_isnan(self):
        """ops.isnan on the GPU is true for NaN only, not for ±inf; where()
        on it keeps a missing observation out of the residual, its
        derivatives and the loss."""
        def prog(E, p, k):
            x = E[0][0]
            return [ops.where(ops.isnan(p[0]), 1.0, 2.0) + x,
                    ops.where(~ops.isnan(p[0]), x - p[0], 0.0),
                    ops.where(ops.isnan(p[0]) | (x > 0.0), x, -x) * x]
        rng = np.random.default_rng(6)
        term, primal, o = make_term(self.dev, rng, extents=(8,), orders=(3,), C=1, n=300,
                                    variants=[[0]], program=prog, P=1)
        fit = Fit(self.dev.tensor(primal), [term])
        pay = o[5].copy()
        pay[::5, 0] = np.nan
        for inf in (False, True):
            if inf:
                pay[1::7, 0], pay[2::7, 0] = np.inf, -np.inf
            term.payload.write(pay)
            want = oracle(o[:5] + (pay,) + o[6:], primal)
            got = fit.residuals()[0]
            np.testing.assert_array_equal(np.isinf(got), np.isinf(want['residuals']))
            self.assertFalse(np.isnan(got).any())
            fin = np.isfinite(want['residuals'])
            np.testing.assert_allclose(got[fin], want['residuals'][fin], rtol=1e-5, atol=1e-6)
        pay[np.isinf(pay)] = 0.0
        term.payload.write(pay)
        want = oracle(o[:5] + (pay,) + o[6:], primal)
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(g, want['gradient']), TOL)
        self.assertLess(abs(fit.loss() / (0.5 * np.square(want['residuals']).sum()) - 1), 1e-6)

    def test_accumulate_and_consts(self):
        rng = np.random.default_rng(7)
        term, primal, o = make_term(self.dev, rng, **CASES['2d_nonlinear'])
        fit = Fit(self.dev.tensor(primal), [term])
        out = self.dev.tensor(np.ones(primal.shape, np.float32))
        fit.gradient(out)                                   # accumulates onto the ones
        want = oracle(o, primal)['gradient']
        self.assertLess(rel_err(out.numpy() - 1, want), TOL)
        fit.set_consts(0, a=-2.5)
        o2 = o[:6] + ({'a': -2.5},)
        fit.gradient(out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o2, primal)['gradient']), TOL)

    def test_several_terms(self):
        rng = np.random.default_rng(11)
        t1, primal, o1 = make_term(self.dev, rng, **CASES['2d_nonlinear'])
        spec = dict(CASES['2d_unsorted'], extents=(9, 7), orders=(4, 3), C=2,
                    program=lambda E, p, k: [E[0][c] - E[1][c] - p[c] for c in range(2)], P=2)
        t2, _, o2 = make_term(self.dev, rng, **spec)
        empty, _, _ = make_term(self.dev, rng, **dict(spec, n=0))
        fit = Fit(self.dev.tensor(primal), [t1, empty, t2])
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        v = rng.standard_normal(primal.shape).astype(np.float32)
        h = fit.hvp(self.dev.tensor(v), self.dev.zeros(primal.shape), accumulate=False).numpy()
        w1, w2 = oracle(o1, primal, v), oracle(o2, primal, v)
        self.assertLess(rel_err(g, w1['gradient'] + w2['gradient']), TOL)
        self.assertLess(rel_err(h, w1['hvp'] + w2['hvp']), TOL)
        r = fit.residuals()
        self.assertEqual([a.shape for a in r], [(900, 2), (0, 2), (2000, 2)])
        exact = 0.5 * sum(np.square(a.astype(np.float64)).sum() for a in r)
        self.assertLess(abs(fit.loss() / exact - 1), 1e-7)       # one rounding per square

    def test_masked_and_nan_residuals(self):
        """A masked sample (a NaN fraction) reads NaN in residuals() and adds
        nothing to the loss or the gradient. A NaN residual at an unmasked
        sample (here a NaN payload) is not a mask: the loss is NaN, and so is
        the gradient at the coefficients that sample addresses, only there."""
        dev, rng = self.dev, np.random.default_rng(41)
        term, primal, o = make_term(dev, rng, **CASES['2d_tables_nan'])
        masked = np.isnan(o[3]['frac']).any(axis=1)
        self.assertTrue(masked.any())
        fit = Fit(dev.tensor(primal), [term])
        r = fit.residuals()[0]
        np.testing.assert_array_equal(np.isnan(r), np.repeat(masked[:, None], 3, 1))
        exact = 0.5 * np.nansum(np.square(r.astype(np.float64)))
        self.assertLess(abs(fit.loss() / exact - 1), 1e-7)

        i = int(np.flatnonzero(~masked)[0])
        pay = o[5].copy()
        pay[i, 0] = np.nan                                  # only residual 0 reads p[0]
        term.payload.write(pay)
        want = oracle(o[:5] + (pay,) + o[6:], primal)
        r = fit.residuals()[0]
        self.assertTrue(np.isnan(r[i, 0]) and not np.isnan(r[i, 1:]).any())
        self.assertLess(rel_err(r, want['residuals']), TOL)
        self.assertTrue(np.isnan(fit.loss()))
        g = fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertTrue(0 < np.isnan(g).sum() < g.size)
        self.assertLess(rel_err(g, want['gradient']), TOL)

    def test_sort_plan_term(self):
        """docs/FIT.md's recipe: a term on plan.x_sorted with its payload
        permuted gives the unsorted term's gradient."""
        dev, rng = self.dev, np.random.default_rng(13)
        spec = CASES['2d_unsorted']
        term, primal, _ = make_term(dev, rng, **spec)
        extents, n = spec['extents'], spec['n']
        axes = [gsvk.upload_axis(dev, np.arange(e + 1, dtype=np.float32)) for e in extents]
        xw = np.stack([rng.uniform(0, e, n) for e in extents], 1).astype(np.float32)
        plan = gsvk.sort_plan(axes, dev.tensor(xw))
        pay = term.payload
        pay_sorted = dev.zeros(pay.shape)
        gsvk.permute(pay, pay_sorted, plan.sample_indices)
        grads = []
        for x, pl in ((plan.x_encoded, pay), (plan.x_sorted, pay_sorted)):
            t = Term(term.tpbs, term.program, x, pl, term.consts)
            fit = Fit(dev.tensor(primal), [t])
            grads.append(fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy())
        self.assertLess(rel_err(grads[1], grads[0]), TOL)

    def test_loss_reduction(self):
        """The GPU loss is the float64 sum of the float32 residuals' squares
        where a float32 reduction is not (one r^2 of 2^30 among 300k ones),
        and gives the same bits twice."""
        dev, rng = self.dev, np.random.default_rng(31)
        n = 300_000
        term, primal, _ = make_term(dev, rng, **dict(CASES['1d_data'], n=n))
        pay = np.ones((n, 2), np.float32)
        pay[n // 3, 1] = 2.0 ** 15
        term.payload.write(pay)
        fit = Fit(dev.zeros(primal.shape), [term])       # r = -p
        exact = 0.5 * (2.0 ** 30 + 2 * n - 1)
        self.assertEqual(fit.loss(), exact)
        out = fit.loss(dev.zeros((2,)))
        hi, lo = out.numpy()
        self.assertEqual(float(hi) + float(lo), exact)
        self.assertNotEqual(float(lo), 0.0)                   # exact only through lo
        term, primal, _ = make_term(dev, rng, **CASES['3d_ns'])
        fit = Fit(dev.tensor(primal), [term])
        self.assertEqual(fit.loss(), fit.loss())

    def test_loss_follows_inputs(self):
        """loss() reuses the last forward's residuals only while the primal,
        positions, bases, payload and constants are unchanged."""
        dev, rng = self.dev, np.random.default_rng(37)
        term, primal, o = make_term(dev, rng, **CASES['2d_nonlinear'])
        p = dev.tensor(primal)
        fit = Fit(p, [term])

        def check(prim, oo):
            want = 0.5 * np.square(oracle(oo, prim)['residuals']).sum()
            self.assertLess(abs(fit.loss() / want - 1), 1e-6)
        fit.gradient(dev.zeros(primal.shape))
        check(primal, o)
        self.assertEqual(fit._lin, fit._lin_state())           # loss reuses the gradient's
        move(p)
        check(p.numpy(), o)
        pay2 = rng.standard_normal(term.payload.shape).astype(np.float32)
        term.payload.write(pay2)
        o = o[:5] + (pay2,) + o[6:]
        check(p.numpy(), o)
        fit.set_consts(0, a=-1.5)
        check(p.numpy(), o[:6] + ({'a': -1.5},))

    def test_hvp_linearisation(self):
        """hvp's J is the last forward's; a changed primal or x linearises again."""
        dev, rng = self.dev, np.random.default_rng(17)
        term, primal, o = make_term(dev, rng, **CASES['3d_ns'])
        p = dev.tensor(primal)
        fit = Fit(p, [term])
        v = rng.standard_normal(primal.shape).astype(np.float32)
        vt, out = dev.tensor(v), dev.zeros(primal.shape)
        fit.gradient(dev.zeros(primal.shape))
        fit.hvp(vt, out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o, primal, v)['hvp']), TOL)
        fit.hvp(vt, out)                                    # accumulates
        self.assertLess(rel_err(out.numpy(), 2 * oracle(o, primal, v)['hvp']), TOL)
        move(p)                                             # the primal moved
        moved = p.numpy()
        fit.diagonal(out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o, moved, diagonal=True)['diagonal']), TOL)
        move(p)
        moved = p.numpy()
        fit.hvp(vt, out, accumulate=False)
        self.assertLess(rel_err(out.numpy(), oracle(o, moved, v)['hvp']), TOL)
        xw = gsvk.unpack_encoded(o[3])                      # positions rewritten
        x2 = gsvk.pack_encoded(np.clip(xw * 0.9 + 0.2, 0, None))
        term.x.write(x2)
        fit.hvp(vt, out, accumulate=False)
        o2 = o[:3] + (x2,) + o[4:]
        self.assertLess(rel_err(out.numpy(), oracle(o2, moved, v)['hvp']), TOL)

    def test_hvp_identities(self):
        """Against the gradient path and finite differences, not the tapes:
        for a linear program J^T J v = grad(v) - grad(0); in general v^T H v
        = |J v|^2 with J v from central differences of the residuals, and
        u^T H v = v^T H u."""
        dev, rng = self.dev, np.random.default_rng(19)
        term, primal, o = make_term(dev, rng, **CASES['3d_order1'])
        v = rng.standard_normal(primal.shape).astype(np.float32)
        gs = []
        for c in (v, np.zeros_like(v)):
            f = Fit(dev.tensor(c), [term])
            gs.append(f.gradient(dev.zeros(primal.shape), accumulate=False).numpy())
        h = f.hvp(dev.tensor(v), dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(h, gs[0] - gs[1]), TOL)
        f = Fit(dev.tensor(v), [term])                 # v may be the primal itself
        h = f.hvp(f.primal, dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(h, gs[0] - gs[1]), TOL)

        term, primal, o = make_term(dev, rng, **CASES['2d_nonlinear'])
        fit = Fit(dev.tensor(primal), [term])
        u, v = (rng.standard_normal(primal.shape).astype(np.float32) for _ in range(2))
        hu, hv = (fit.hvp(dev.tensor(a), dev.zeros(primal.shape), accumulate=False).numpy()
                  .astype(np.float64) for a in (u, v))
        eps, c = 1e-4, primal.astype(np.float64)
        jv = (oracle(o, c + eps * v)['residuals'] - oracle(o, c - eps * v)['residuals']) / (2 * eps)
        vhv = float((v * hv).sum())
        self.assertLess(abs(vhv / np.square(jv).sum() - 1), 1e-5)
        self.assertLess(abs(float((u * hv).sum()) - float((v * hu).sum())), 1e-5 * vhv)

    def test_diagonal_is_hvp_of_units(self):
        """diag(J^T J)_i = (J^T J e_i)_i for every coefficient, through hvp
        (no jacobian tape), with and without taps sharing a coefficient."""
        dev = self.dev
        for name in ('2d_nonlinear', '1d_wrap', '2d_dup_table'):
            with self.subTest(name):
                term, primal, _ = make_term(dev, np.random.default_rng(23), **CASES[name])
                fit = Fit(dev.tensor(primal), [term])
                dg = fit.diagonal(dev.zeros(primal.shape), accumulate=False).numpy().reshape(-1)
                e, out = np.zeros(primal.size, np.float32), dev.zeros(primal.shape)
                et = dev.zeros(primal.shape)
                want = np.empty(primal.size)
                for i in range(primal.size):
                    e[:] = 0
                    e[i] = 1
                    et.write(e.reshape(primal.shape))
                    want[i] = fit.hvp(et, out, accumulate=False).numpy().reshape(-1)[i]
                self.assertLess(rel_err(dg, want), TOL)

    def test_diagonal_follows_tables(self):
        """A table rewritten to put two taps on one coefficient switches the
        diagonal to merging them (and back)."""
        dev, rng = self.dev, np.random.default_rng(29)
        spec = dict(CASES['2d_dup_table'], tables=[np.array([[0, 1, 2], [2, 0, 1]], np.int32),
                                                   np.array([[0, 1, 2]], np.int32)])
        term, primal, o = make_term(dev, rng, **spec)
        fit = Fit(dev.tensor(primal), [term])
        out = dev.zeros(primal.shape)
        tabs = o[2]
        for row in ([[0, 1, 2], [2, 0, 1]], [[0, 1, 3], [2, 2, 1]], [[0, 1, 2], [2, 0, 1]]):
            tab0 = np.array(row, np.int32)
            term.tpbs[0][0].table.write(tab0)
            o2 = o[:2] + ([tab0, tabs[1]],) + o[3:]
            fit.diagonal(out, accumulate=False)
            self.assertLess(rel_err(out.numpy(), oracle(o2, primal, diagonal=True)['diagonal']), TOL)


class FitLockOrder(unittest.TestCase):
    def test_no_transfer_under_device_lock(self):
        """Every Fit call, from construction on: no Device transfer starts under
        the device lock (tests/common.py transfer_lock_order). The term has
        constants, a nonlinear program (hvp's y buffer) and tables that are
        not the identity (the diagonal reads them back)."""
        dev = device_under_test()
        spec = dict(CASES['2d_nonlinear'], tables=[np.array([[0, 1, 2, 3]], np.int32),
                                                   np.array([[0, 1, 2]], np.int32)])
        term, primal, _ = make_term(dev, np.random.default_rng(3), **spec)
        p, v, out = dev.tensor(primal), dev.tensor(primal), dev.zeros(primal.shape)
        bad = []
        with transfer_lock_order(dev, bad):
            fit = Fit(p, [term])
            fit.set_consts(0, a=0.5)
            fit.residuals()
            fit.loss()
            fit.gradient(out)
            fit.hvp(v, out)
            fit.diagonal(out)
            term.tpbs[0][0].table.write(np.array([[1, 2, 3, 0]], np.int32))
            fit.diagonal(out)                        # the tables are read back again
            fit.loss()
        self.assertEqual(bad, [], '\n'.join(bad))


class FitValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def base(self, **kw):
        rng = np.random.default_rng(1)
        return make_term(self.dev, rng, **{**CASES['2d_nonlinear'], **kw})

    # Data errors surface at the first pass, where gsvk checks the call.
    def test_addressing_must_match(self):
        term, primal, _ = self.base()
        b = term.tpbs[1][0]
        term.tpbs[1][0] = gsvk.Basis1D(b.coefficients, 2, b.table)
        with self.assertRaisesRegex(InvalidError, 'addressing'):
            Fit(self.dev.tensor(primal), [term]).residuals()
        term, primal, _ = self.base()
        other = gsvk.upload_basis(self.dev, np.ones((3, 4, 4), np.float32))
        term.tpbs[1][0] = other
        with self.assertRaisesRegex(ShapeError, 'addressing'):
            Fit(self.dev.tensor(primal), [term]).residuals()

    def test_shapes_and_limits(self):
        term, primal, _ = self.base()
        with self.assertRaises((NdimError, ShapeError)):
            Fit(self.dev.zeros((9, 7, 2, 2)), [term]).residuals()
        with self.assertRaisesRegex(InvalidError, 'components'):
            Fit(self.dev.zeros((9, 7, 17)), [term])
        term.payload = self.dev.zeros((5, 2))
        with self.assertRaises(ShapeError):
            Fit(self.dev.tensor(primal), [term]).residuals()
        term, primal, _ = self.base()
        term.x = self.dev.zeros(term.x.shape)                  # float32, not ENCODED
        with self.assertRaisesRegex(InvalidError, 'ENCODED'):
            Fit(self.dev.tensor(primal), [term])
        term, primal, _ = self.base(degp1=16, variants=[[0, 0]],
                                    program=lambda E, p, k: [E[0][0] - p[0]])
        with self.assertRaisesRegex(InvalidError, 'degp1'):
            Fit(self.dev.tensor(primal), [term]).residuals()
        term, primal, _ = self.base(variants=[[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]],
                                    program=lambda E, p, k: [sum((E[j][0] for j in range(5)), 0.0)
                                                             - p[0]])
        with self.assertRaisesRegex(InvalidError, 'distinct pieces'):
            Fit(self.dev.tensor(primal), [term]).residuals()

    def test_diagonal_limit(self):
        """A Jacobian over the scatter's 128 values fails diagonal() only."""
        term, primal, _ = self.base(extents=(9,), orders=(4,), C=16, n=300,
                                    variants=[[0], [1], [2], [3]], P=1,
                                    program=lambda E, p, k: [
                                        sum((E[j][c] for j in range(4) for c in range(16)), 0.0)
                                        * (m + 1) - p[0] for m in range(3)])
        fit = Fit(self.dev.tensor(primal), [term])
        fit.gradient(self.dev.zeros(primal.shape))
        with self.assertRaisesRegex(InvalidError, 'at most 128'):
            fit.diagonal(self.dev.zeros(primal.shape))

    def test_unused_tpbs_do_not_count(self):
        """Only the tpbs the program reads are evaluated (5 variants, 2 read)."""
        term, primal, o = self.base(variants=[[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]],
                                    program=lambda E, p, k: [E[4][0] + E[0][1] - p[0]])
        fit = Fit(self.dev.tensor(primal), [term])
        g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(g, oracle(o, primal)['gradient']), TOL)

    def test_outputs(self):
        term, primal, _ = self.base()
        p = self.dev.tensor(primal)
        fit = Fit(p, [term])
        with self.assertRaises(ShapeError):
            fit.gradient(self.dev.zeros((9, 7, 1)))
        with self.assertRaises(InvalidError):
            fit.gradient(p)
        v = self.dev.zeros(primal.shape)
        with self.assertRaisesRegex(InvalidError, 'must not be v'):
            fit.hvp(v, v)
        with self.assertRaises(ShapeError):
            fit.hvp(self.dev.zeros((9, 7, 1)), v)
        with self.assertRaisesRegex(InvalidError, 'no constants'):
            fit.set_consts(0, b=1.0)

    def test_freed_tensor(self):
        term, primal, _ = self.base()
        fit = Fit(self.dev.tensor(primal), [term])
        fit.gradient(self.dev.zeros(primal.shape))
        term.payload.free()
        with self.assertRaisesRegex(InvalidError, 'freed'):
            fit.gradient(self.dev.zeros(primal.shape))

    def test_drop_and_rebuild(self):
        """Dropped fits return their slots; new fits reuse them."""
        term, primal, o = self.base()
        want = oracle(o, primal)['gradient']
        for _ in range(6):
            fit = Fit(self.dev.tensor(primal), [term])
            g = fit.gradient(self.dev.zeros(primal.shape), accumulate=False)
            self.assertLess(rel_err(g.numpy(), want), TOL)
            del fit
            gc.collect()


if __name__ == '__main__':
    unittest.main()
