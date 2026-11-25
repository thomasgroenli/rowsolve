"""The passes' per-residual losses and row weights (docs/LOSS.md): psi and
rho as the fit traces them, against central differences and the wrapped
Gaussian's definition; validation; every pass with losses on
the GPU against the float64 oracle and a dense one. Device under test:
$GSVK_TEST_DEVICE (default 0)."""

from __future__ import annotations

import math
import types
import unittest
import zlib

import numpy as np

import gsvk
from gsvk import ops
from gsvk import reference as ref
from gsvk.errors import InvalidError
from rowsolve.fit import Fit, Term
from tests.cases import CASES, make_term, ns3
from tests.common import device_under_test, rel_err
from tests.oracle import fit_term

TOL = 5e-6
_MOVE = gsvk.Map(lambda c, k: [0.9 * c + 0.01])


def move(p):
    _MOVE([p], [p])


def cauchy(r, p, k):
    """rho'' <= 1 everywhere: the default W = 1 bounds it."""
    return 0.5 * k.c2 * ops.log1p(r * r / k.c2)


def cauchy_irls(r, p, k):
    """Cauchy with its IRLS weight psi / r, a W that depends on r."""
    return cauchy(r, p, k), 1.0 / (1.0 + r * r / k.c2)


def huber(r, p, k):
    a = abs(r)
    return ops.where(a <= k.d, 0.5 * r * r, k.d * (a - 0.5 * k.d))


def wrapped(r, p, k):
    """docs/LOSS.md §1: the wrapped Gaussian of period k.m at sigma = k.tau m,
    less its value at 0."""
    m = k.m
    s2 = (k.tau * m) ** 2
    rr = ops.wrap(r, m)
    em = ops.exp(-m * (m - 2 * rr) / (2 * s2))
    ep = ops.exp(-m * (m + 2 * rr) / (2 * s2))
    c = 2 * ops.exp(-m * m / (2 * s2))
    return 0.5 * rr * rr - s2 * ops.log1p(em + ep) + s2 * ops.log1p(c)


def cosine(r, p, k):
    """(1 - cos qr) / q^2, q = 2 pi / m, written without its cancellation
    near 0. q is a constant: a Python 2 pi would be a float32 literal, which
    moves the loss's zeros at multiples of m by 3e-8 relative."""
    return 2 * ops.sin(0.5 * k.q * r) ** 2 / k.q ** 2


def half_square(r, p, k):
    return 0.5 * r * r


def wrapped_oracle(r, m, tau):
    """The wrapped Gaussian by its definition, in float64: -s2 log sum_b
    exp(-u_b^2 / 2 s2) over u = wrap(r) + b m, b in {-1, 0, 1}, less its value
    at 0; psi the branches' softmax-weighted average of u."""
    s2 = (tau * m) ** 2

    def lse(rr):
        u = rr[None] + m * np.array([-1.0, 0.0, 1.0])[:, None]
        e = -0.5 * u * u / s2
        em = e.max(0)
        w = np.exp(e - em)
        return -s2 * (em + np.log(w.sum(0))), (w * u).sum(0) / w.sum(0)
    rr = r - m * np.round(r / m)
    rho, psi = lse(rr)
    return rho - lse(np.zeros(1))[0], psi


def host(loss, r, P, consts):
    """A loss on numpy values: (rho, W), W None when the loss gives none."""
    out = loss(r, [P[:, i] for i in range(P.shape[1])], types.SimpleNamespace(**consts))
    return out if isinstance(out, tuple) else (out, None)


def residual_scale(case: str) -> float:
    """The plain residuals' median magnitude at make_term's primal: a robust
    loss's scale, so that psi is not far below r (a gradient far below the
    residuals' float32 error is conditioning, not the kernels)."""
    cfg = CASES[case]
    rng = np.random.default_rng(zlib.crc32(case.encode()))
    _, primal, o = make_term(device_under_test(), rng, **cfg)
    return float(np.nanmedian(np.abs(fit_term(*o[:4], primal, *o[4:])['residuals'])))


class Losses(unittest.TestCase):
    """The losses as the fit traces them (gsvk.vjp at r), on the host."""

    def test_psi_and_rho(self):
        """psi = rho'(r) and rho, traced as the fit's passes trace them,
        against central differences of the loss evaluated on numpy (not
        the tracer), and the wrapped Gaussian against its definition."""
        rng = np.random.default_rng(1)
        n = 4000
        consts = {'c2': 0.7, 'd': 0.4, 'm': 1.3, 'tau': 0.12, 'q': 2 * math.pi / 1.3}
        r = rng.uniform(-3.0, 3.0, n)
        r = r[np.abs(np.abs(r) - consts['d']) > 1e-3]                    # Huber's kinks
        r = r[np.abs(np.abs(r / consts['m'] - np.round(r / consts['m'])) - 0.5) > 1e-3]
        n = len(r)
        P = np.zeros((n, 1))
        # E[0][0] at sample s is r[s]: an order-1 constant piece over n cells.
        x = gsvk.pack_encoded(np.arange(n, dtype=np.float64)[:, None])
        names = tuple(sorted(consts))
        for loss in (cauchy, huber, wrapped, cosine, half_square):
            with self.subTest(loss.__name__):
                def program(loss):
                    def prog(E, p, k):
                        val, pb = gsvk.vjp(lambda rr: loss(rr, p, k), E[0][0])
                        return [val, pb(1.0)[0]]
                    return prog
                g = gsvk.Gather(program(loss), components=1, k=names)
                out = ref.gather(g, [[gsvk.Basis1D(np.ones((1, 1, 1), np.float32))]], x,
                                 r[:, None], ins=[P], k=consts)[0]
                rho, G = out[:, 0], out[:, 1]
                h = 1e-6
                fd = (host(loss, r + h, P, consts)[0] - host(loss, r - h, P, consts)[0]) / (2 * h)
                np.testing.assert_allclose(rho, host(loss, r, P, consts)[0], rtol=1e-12,
                                           atol=1e-15)
                np.testing.assert_allclose(G, fd, rtol=1e-7, atol=1e-8)
                if loss is wrapped:
                    want_rho, want_psi = wrapped_oracle(r, consts['m'], consts['tau'])
                    np.testing.assert_allclose(rho, want_rho, atol=1e-14)
                    np.testing.assert_allclose(G, want_psi, atol=1e-13)

    def test_reads_lin(self):
        """hvp and diagonal need a current forward when a pass reads the saved
        state: saved jet entries, or a W that depends on r."""
        dev = device_under_test()
        lin = lambda E, p, k: [E[0][0] - p[0]]
        quad = lambda E, p, k: [E[0][0] * E[0][0] - p[0]]
        for prog, loss, want in ((lin, None, False), (lin, cauchy, False),
                                 (lin, lambda r, p, k: (half_square(r, p, k), p[0] * k.c2), False),
                                 (lin, cauchy_irls, True), (quad, None, True),
                                 (quad, cauchy, True)):
            with self.subTest(want=want):
                term, primal, _ = make_term(dev, np.random.default_rng(1),
                                            **dict(CASES['1d_data'], program=prog,
                                                   consts={'c2': 0.5}))
                term.loss = loss
                self.assertEqual(Fit(dev.tensor(primal), [term]).plans[0].reads_lin, want)

    def test_errors(self):
        dev = device_under_test()
        prog = lambda E, p, k: [E[0][0] - p[0], E[0][0] * 2.0]
        held = []

        def keep(r, p, k):
            held.append(r)
            return 0.5 * r * r
        bad = {
            'no r': lambda r, p, k: p[0] * 2.0,
            'a number': lambda r, p, k: 3.0,
            'three values': lambda r, p, k: (r * r, 1.0, 2.0),
            'a string': lambda r, p, k: 'rho',
            'negative W': lambda r, p, k: (r * r, -1.0),
            'NaN W': lambda r, p, k: (r * r, float('nan')),
            'unknown k': lambda r, p, k: r * r * k.nope,
            'payload column': lambda r, p, k: r * r * p[3],
        }
        term, primal, _ = make_term(dev, np.random.default_rng(2),
                                    **dict(CASES['1d_data'], program=prog, P=1,
                                           consts={'c2': 1.0}))
        P = dev.tensor(primal)
        for what, loss in bad.items():
            with self.subTest(what), self.assertRaises(InvalidError):
                term.loss = loss
                Fit(P, [term])
        for loss in ([cauchy], [cauchy, None, None], [cauchy, 'x'], 'cauchy', 3):
            with self.subTest(repr(loss)), self.assertRaises(InvalidError):
                term.loss = loss
                Fit(P, [term])
        with self.assertRaises(InvalidError):          # another residual's r
            term.loss = [keep, lambda r, p, k: r * held[0]]
            Fit(P, [term])


class FitLoss(unittest.TestCase):
    """The fit's passes with losses, on the GPU."""

    @classmethod
    def setUpClass(cls):
        cls.dev = device_under_test()

    def make(self, case, loss, seed=None, **consts):
        """make_term with a loss, and the oracle with it."""
        rng = np.random.default_rng(zlib.crc32(case.encode()) if seed is None else seed)
        cfg = dict(CASES[case])
        cfg['consts'] = dict(cfg.get('consts') or {}, **consts)
        term, primal, o = make_term(self.dev, rng, **cfg)
        term.loss = loss
        return term, primal, o, rng

    def check(self, fit, primal, o, loss, rng, tol=TOL):
        v = rng.standard_normal(primal.shape).astype(np.float32)
        want = fit_term(*o[:4], primal, *o[4:], v=v, diagonal=True, loss=loss)
        dev = self.dev
        g = fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy()
        h = fit.hvp(dev.tensor(v), dev.zeros(primal.shape), accumulate=False).numpy()
        dg = fit.diagonal(dev.zeros(primal.shape), accumulate=False).numpy()
        self.assertLess(rel_err(g, want['gradient']), tol)
        self.assertLess(rel_err(h, want['hvp']), tol)
        self.assertLess(rel_err(dg, want['diagonal']), tol)
        self.assertLess(abs(fit.loss() / want['loss'] - 1), 1e-6)
        return want

    def test_cases_against_oracle(self):
        """Every pass, against reference.fit_term with the same loss: a loss
        on every residual (W = 1), a weight W(r), and a per-residual list."""
        for case in ('1d_data', '2d_nonlinear', '3d_ns', '2d_tables_nan', '1d_wrap',
                     '2d_dup_table', '2d_16ch_jet64'):
            c2 = residual_scale(case) ** 2
            M = gsvk.Derivatives(CASES[case]['program']).n_outputs
            variants = [('cauchy', cauchy), ('irls', cauchy_irls),
                        ('list', [cauchy_irls if m % 2 == 0 else None for m in range(M)])]
            if M > 8:                       # W(r) on 16 residuals: the tapes' limits
                variants = [variants[0], ('list', [cauchy_irls] + [None] * (M - 1))]
            for name, loss in variants:
                with self.subTest(case=case, loss=name):
                    term, primal, o, rng = self.make(case, loss, c2=c2)
                    fit = Fit(self.dev.tensor(primal), [term])
                    self.check(fit, primal, o, loss, rng)

    def test_dense_oracle(self):
        """Independent of the tapes: J by central differences of the oracle's
        residuals, rho, W and psi (central differences) from the loss on
        numpy. gradient = J^T psi, hvp = J^T W J v, diagonal = diag(J^T W J),
        loss = sum rho."""
        dev = self.dev
        for case, loss in (('2d_nonlinear', [cauchy_irls, cosine]), ('1d_data', wrapped)):
            with self.subTest(case):
                consts = dict(c2=0.5, d=0.3, m=1.1, tau=0.15, q=2 * math.pi / 1.1)
                rng = np.random.default_rng(7)
                cfg = dict(CASES[case], n=300, consts=dict(CASES[case].get('consts') or {},
                                                           **consts))
                term, primal, o = make_term(dev, rng, **cfg)
                term.loss = loss
                K = cfg['consts']
                res = lambda c: fit_term(*o[:4], c, *o[4:])['residuals']
                r = res(primal)
                n, M = r.shape
                flat = primal.astype(np.float64).ravel()
                J = np.zeros((n * M, flat.size))
                for i in range(flat.size):
                    e = np.zeros_like(flat)
                    e[i] = 1e-5
                    J[:, i] = ((res((flat + e).reshape(primal.shape))
                                - res((flat - e).reshape(primal.shape))) / 2e-5).ravel()
                P = o[5].astype(np.float64)
                losses = loss if isinstance(loss, list) else [loss] * M
                rho, W, psi = np.zeros((n, M)), np.ones((n, M)), np.zeros((n, M))
                for m, f in enumerate(losses):
                    rho[:, m], w = host(f, r[:, m], P, K)
                    if w is not None:
                        W[:, m] = w
                    psi[:, m] = (host(f, r[:, m] + 1e-6, P, K)[0]
                                 - host(f, r[:, m] - 1e-6, P, K)[0]) / 2e-6
                Wf, v = W.ravel(), rng.standard_normal(flat.size)
                H = J.T @ (Wf[:, None] * J)
                fit = Fit(dev.tensor(primal), [term])
                g = fit.gradient(dev.zeros(primal.shape), accumulate=False).numpy().ravel()
                hv = fit.hvp(dev.tensor(v.reshape(primal.shape).astype(np.float32)),
                             dev.zeros(primal.shape), accumulate=False).numpy().ravel()
                dg = fit.diagonal(dev.zeros(primal.shape), accumulate=False).numpy().ravel()
                # The GPU's sin and exp: as test_fit's 2d_transcendental.
                self.assertLess(rel_err(g, J.T @ psi.ravel()), 5e-5)
                self.assertLess(rel_err(hv, H @ v), 5e-5)
                self.assertLess(rel_err(dg, np.diag(H)), 5e-5)
                self.assertLess(abs(fit.loss() / rho.sum() - 1), 1e-6)

    def test_row_weights(self):
        """Row weights multiply each residual's loss and its Gauss-Newton
        weight (w rho, w W): a payload column on some residuals and a
        constant on the others, plain and lossy, against the oracle with the
        weight folded into each loss."""
        from rowsolve.fit import _split
        for case in ('2d_nonlinear', '3d_ns'):
            with self.subTest(case=case):
                c2 = residual_scale(case) ** 2
                M = gsvk.Derivatives(CASES[case]['program']).n_outputs
                losses = [cauchy_irls if m % 2 == 0 else None for m in range(M)]
                term, primal, o, rng = self.make(case, losses, c2=c2, wk=1.7)
                n = len(o[3])
                base = np.zeros((n, 0), np.float32) if o[5] is None else o[5]
                P = base.shape[1]
                pay = np.column_stack([base, rng.uniform(0.2, 2.0, n)]).astype(np.float32)
                term.payload = self.dev.tensor(pay)
                term.weights = [('p', P) if m % 3 == 0 else ('k', 'wk') if m % 3 == 1 else None
                                for m in range(M)]

                def folded(m):
                    def f(r, p, k):
                        w = [p[P], k.wk, 1.0][m % 3]
                        if losses[m] is None:
                            return w * (0.5 * (r * r)), w
                        rho, W = _split(losses[m](r, p, k))
                        return w * rho, w * (1.0 if W is None else W)
                    return f
                fit = Fit(self.dev.tensor(primal), [term])
                self.check(fit, primal, (*o[:5], pay, o[6]), [folded(m) for m in range(M)], rng)

    def test_default_weight_is_the_plain_gauss_newton(self):
        """A W = 1 loss: hvp and diagonal are the plain term's (the
        same tapes, at the same r); an explicit 1/2 r^2 loss gives the plain
        loss bit for bit and its gradient."""
        dev = self.dev
        out = {}
        for name, loss in (('plain', None), ('cauchy', cauchy), ('half', half_square)):
            term, primal, o, rng = self.make('3d_ns', loss, c2=4.0)
            v = dev.tensor(rng.standard_normal(primal.shape).astype(np.float32))
            fit = Fit(dev.tensor(primal), [term])
            z = lambda: dev.zeros(primal.shape)
            out[name] = dict(g=fit.gradient(z(), accumulate=False).numpy(),
                             h=fit.hvp(v, z(), accumulate=False).numpy(),
                             d=fit.diagonal(z(), accumulate=False).numpy(), L=fit.loss())
        # The tapes are the same (Tracer checks the words); the scatter's
        # float atomics are not ordered (llvmpipe: 1.2e-6 on the diagonal).
        for name in ('cauchy', 'half'):
            for q in ('h', 'd'):
                self.assertLess(rel_err(out[name][q], out['plain'][q]), 2e-5, (name, q))
        self.assertEqual(out['half']['L'], out['plain']['L'])
        self.assertLess(rel_err(out['half']['g'], out['plain']['g']), 2e-5)

    def test_masked_samples(self):
        """rho = 1/2 (r - 1)^2 has psi(0) = -1 and rho(0) = 1/2: a masked
        sample (its saved row is zeros) still adds nothing to any pass."""
        shifted = lambda r, p, k: 0.5 * (r - 1.0) ** 2
        term, primal, o, rng = self.make('2d_tables_nan', shifted)
        masked = np.isnan(o[3]['frac']).any(axis=1)
        self.assertTrue(masked.any())
        fit = Fit(self.dev.tensor(primal), [term])
        want = self.check(fit, primal, o, shifted, rng)
        r = fit.residuals()[0]
        self.assertTrue(np.isnan(r[masked]).all())
        exact = 0.5 * np.nansum(np.square(r.astype(np.float64) - 1.0))
        self.assertLess(abs(fit.loss() / exact - 1), 1e-7)
        self.assertLess(abs(want['loss'] / exact - 1), 1e-7)

    def test_constants_need_no_new_pipeline(self):
        """The wrapped loss's tau and period are k constants: set_consts
        changes the passes, not the programs or their pipelines."""
        term, primal, o, rng = self.make('1d_data', wrapped, m=1.1, tau=0.1)
        fit = Fit(self.dev.tensor(primal), [term])
        self.check(fit, primal, o, wrapped, rng)
        p = fit.plans[0]
        progs = (p.fwd, p.bwd, p.tan, p.hvp, p.diag)
        pipes = [len(g._slots[next(iter(g._slots))].variants) for g in progs]
        L = fit.loss()
        fit.set_consts(0, tau=0.25)
        o = o[:6] + (dict(o[6], tau=0.25),)
        self.check(fit, primal, o, wrapped, rng)
        self.assertNotEqual(fit.loss(), L)
        self.assertEqual((p.fwd, p.bwd, p.tan, p.hvp, p.diag), progs)
        self.assertEqual([len(g._slots[next(iter(g._slots))].variants) for g in progs], pipes)

    def test_weight_of_r_relinearises(self):
        """A linear program's hvp and diagonal skip the forward; with a W(r)
        they read r, so after the primal moves they run it first."""
        dev = self.dev
        for loss, nonlinear in ((cauchy, False), (cauchy_irls, True)):
            with self.subTest(loss.__name__):
                term, primal, o, rng = self.make('1d_data', loss, c2=0.5)
                P = dev.tensor(primal)
                fit = Fit(P, [term])
                self.assertEqual(fit._nonlinear, nonlinear)
                fit.gradient(dev.zeros(primal.shape))
                moved = primal + 0.7 * rng.standard_normal(primal.shape).astype(np.float32)
                P.write(moved)
                v = rng.standard_normal(primal.shape).astype(np.float32)
                want = fit_term(*o[:4], moved, *o[4:], v=v, diagonal=True, loss=loss)
                h = fit.hvp(dev.tensor(v), dev.zeros(primal.shape), accumulate=False).numpy()
                self.assertLess(rel_err(h, want['hvp']), TOL)
                P.write(primal)
                d = fit.diagonal(dev.zeros(primal.shape), accumulate=False).numpy()
                want = fit_term(*o[:4], primal, *o[4:], diagonal=True, loss=loss)
                self.assertLess(rel_err(d, want['diagonal']), TOL)

    def test_capture_relinearises_a_weight_of_r(self):
        """A captured hvp of a linear program with W(r) took the saved state
        as current; after the primal moves outside, the replay runs the forwards first,
        as an issued hvp would."""
        dev = self.dev
        ws = []
        for _ in range(2):
            term, primal, o, rng = self.make('1d_data', cauchy_irls, seed=5, c2=0.5)
            w = types.SimpleNamespace(fit=Fit(dev.tensor(primal), [term]),
                                      v=dev.tensor(rng.standard_normal(primal.shape)
                                                   .astype(np.float32)),
                                      hv=dev.zeros(primal.shape), g=dev.zeros(primal.shape))
            w.fit.gradient(w.g, accumulate=False)
            ws.append(w)
        a, b = ws
        a.fit.hvp(a.v, a.hv, accumulate=False)
        with dev.capture() as cg:
            b.fit.hvp(b.v, b.hv, accumulate=False)
        for w in ws:
            move(w.fit.primal)
        a.fit.hvp(a.v, a.hv, accumulate=False)
        cg.replay()
        self.assertLess(rel_err(b.hv.numpy(), a.hv.numpy()), 2e-5)
        self.assertEqual(b.fit._lin, b.fit._lin_state())


if __name__ == '__main__':
    unittest.main()
