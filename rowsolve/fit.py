"""The solver's passes (docs/FIT.md): least squares of one coefficient
tensor against terms with programmable residuals, on gsvk's core. Each pass
is a gsvk.Gather or gsvk.Scatter of a program derived with
gsvk.Derivatives, and the loss a gsvk.Map sum.

A :class:`Term` is a set of sample positions bound to a space on a device,
with the tpbs evaluated there, per-sample payload and a residual program::

    def pde(E, p, k):                     # E[j][c]: tpb j on channel c at the sample
        return [E[1][0] + E[2][0] - p[0]]  # p[i]: payload column; k.name: a constant

    term = Term([tpb_xx, tpb_yy], pde, x_col, payload=f)
    fit = Fit(primal, [data_term, term])
    fit.gradient(g)                       # g += d loss / d primal
    fit.hvp(v, hv)                        # hv += J^T W J v

The loss is the sum over terms, samples and residuals of w rho(r): rho is
1/2 r^2 unless the term gives the residual a loss ``rho(r, p, k)`` or
``(rho, W)``, w the residual's row weight (docs/LOSS.md). The gradient is J^T psi with psi = rho'(r) (gsvk.vjp
of the loss at r); hvp and diagonal use J^T W J with the loss's weight W
(default 1). A sample with a NaN fraction in x is masked: it adds nothing,
and :meth:`Fit.residuals` reads NaN for it.

Per term the passes are:
- forward: a Gather of the program, writing each sample's residuals and
  the jet entries its derivatives read (Derivatives.saved), and each
  residual's rho in a second output;
- gradient: a Scatter of D.vjp seeded with psi;
- hvp: a Gather over v of D.jvp (y = J v), then a Scatter of D.vjp seeded
  with W y;
- diagonal: a Scatter of sqrt(W) J (D.jacobian) through a tap that squares
  each (residual, channel) group's sum at the tap;
- loss: a Map sum of the rho output into a (hi, lo) pair per term, then one
  over the pairs.

J is taken at the last forward's primal: hvp and diagonal run the forwards
first only if a term reads its saved state (a nonlinear program, or a W
that depends on r) and an input moved since. Inside a capture this holds at
replay too (gsvk Capture.before_replay / after_replay).
"""

from __future__ import annotations

import weakref

import numpy as np

import gsvk

__all__ = ['Fit', 'Term', 'kernels']

_F32 = np.dtype(np.float32)


class Term:
    """One set of sample positions of a :class:`Fit`.

    tpbs    : sequence of tpbs, each a sequence of gsvk.Basis1D, one per
              primal dim; in every dim they share order, coef_period, stride
              and table (the same tensor), their pieces may differ.
    program : ``fn(E, p, k) -> [residuals]``.
    x       : (n, ndim) gsvk.ENCODED sample positions (sorted by cell is much
              faster for the scatters).
    payload : (n, P) float32 per-sample data, rows in x's order, or None.
    consts  : {name: value} the program may read as ``k.name``; change them
              with :meth:`Fit.set_consts`.
    loss    : each residual's loss. None: 1/2 r^2. A callable ``loss(r, p, k)
              -> rho`` or ``-> (rho, W)`` for every residual, or a list with
              one per residual (None for 1/2 r^2). W >= 0 is the loss's
              Gauss-Newton weight, by default 1 (docs/LOSS.md §2).
    weights : each residual's row weight w, multiplying its loss (w rho) and
              its Gauss-Newton weight (w W): ``('k', name)`` a constant,
              ``('p', column)`` a payload column, None 1. None: 1 for every
              residual.
    kernels : the term's :class:`_Kernels`, built once and shared by every
              space the term is bound to (None: built for this fit).
    """

    def __init__(self, tpbs, program, x, payload=None, consts=None, loss=None, weights=None,
                 kernels=None):
        self.tpbs = [list(t) for t in tpbs]
        self.program = program
        self.x = x
        self.payload = payload
        self.consts = {str(k): float(v) for k, v in (consts or {}).items()}
        self.loss = loss
        self.weights = weights
        self.kernels = kernels


def _split(v):
    """A loss's value: rho, or (rho, W) -> (rho, W or None)."""
    if isinstance(v, (tuple, list)):
        if len(v) != 2:
            raise gsvk.InvalidError(f'loss returned {len(v)} values; return rho, or (rho, W)')
        return v[0], v[1]
    return v, None


def _depends_on_r(f) -> tuple:
    """(rho depends on r, W depends on r), from scratch traces of the loss
    with r as a jet entry."""
    rho = gsvk.Derivatives(lambda E, p, k: [_split(f(E[0][0], p, k))[0]])
    w = gsvk.Derivatives(lambda E, p, k: [_w_value(f(E[0][0], p, k))])
    return bool(rho.jet), bool(w.jet)


def _w_value(v):
    w = _split(v)[1]
    return 1.0 if w is None else w


class _Kernels:
    """A term's passes as gsvk kernels, built without a device: the forward
    gather and the gradient's scatter at once, the hvp's tangent gather and
    scatter and the diagonal's scatter when first used. They depend on the
    programs, the weights and the constants' names, not on a space, so one
    set serves every space the term is bound to.

    program : fn(E, p, k) -> residuals; loss, weights: as :class:`Term`'s;
    names   : the constants' names; P: the payload's columns; C: channels."""

    def __init__(self, program, loss, weights, names, P: int, C: int, what: str = 'term'):
        self.names, self.P, self._C = tuple(names), int(P), int(C)
        prog = program
        D = self.D = gsvk.Derivatives(prog)
        if not D.jet:
            raise gsvk.InvalidError(f'{what}: the residuals do not depend on any E[j][c]')
        M = self.M = D.n_outputs
        ns = len(D.saved)
        self.n_saved = M + ns
        if loss is None:
            fs = [None] * M
        elif callable(loss):
            fs = [loss] * M
        else:
            if isinstance(loss, (str, bytes)) or not hasattr(loss, '__iter__'):
                raise gsvk.InvalidError(f'{what}: loss must be a callable, a list of them (None '
                                        f'for 1/2 r^2) or None, not a {type(loss).__name__}')
            fs = list(loss)
            if len(fs) != M:
                raise gsvk.InvalidError(f'{what}: loss has {len(fs)} entries for {M} residuals')
        weights_read_r = False
        for m, f in enumerate(fs):
            if f is None:
                continue
            if not callable(f):
                raise gsvk.InvalidError(f'{what}: loss[{m}] is a {type(f).__name__}, not a '
                                        'callable or None')
            rho_r, w_r = _depends_on_r(f)
            if not rho_r:
                raise gsvk.InvalidError(f'{what}: loss {m} does not depend on r')
            weights_read_r |= w_r
        self.losses = fs
        ws = [None] * M if weights is None else list(weights)
        if len(ws) != M:
            raise gsvk.InvalidError(f'{what}: weights has {len(ws)} entries for {M} residuals')
        for m, w in enumerate(ws):
            if w is None:
                continue
            if not (isinstance(w, tuple) and len(w) == 2 and w[0] in ('k', 'p')):
                raise gsvk.InvalidError(f"{what}: weights[{m}] is {w!r}: ('k', name), "
                                        "('p', column) or None")
            if w[0] == 'k' and w[1] not in self.names:
                raise gsvk.InvalidError(f'{what}: weights[{m}] reads k.{w[1]}, not among the '
                                        f'consts {list(self.names)}')
            if w[0] == 'p' and not 0 <= int(w[1]) < P:
                raise gsvk.InvalidError(f'{what}: weights[{m}] reads p[{w[1]}]; the payload has '
                                        f'{P} columns')
        self.weights = ws
        # hvp and diagonal read the saved state: saved jet entries, or a W(r).
        self.reads_lin = bool(D.saved) or weights_read_r
        names = self.names
        sv = lambda s: [s[M + i] for i in range(ns)]

        def row_weight(m, p, k):
            w = ws[m]
            if w is None:
                return None
            return getattr(k, w[1]) if w[0] == 'k' else p[int(w[1])]

        def rho(m, r, p, k):
            v = 0.5 * (r * r) if fs[m] is None else _split(fs[m](r, p, k))[0]
            w = row_weight(m, p, k)
            return v if w is None else w * v

        def weight(m, r, p, k):
            """The Gauss-Newton weight: the row weight times the loss's W."""
            W = None
            if fs[m] is not None:
                W = _split(fs[m](r, p, k))[1]
                if isinstance(W, (int, float)) and not (np.isfinite(W) and W >= 0.0):
                    raise gsvk.InvalidError(f'{what}: loss {m}: W = {W}; a Gauss-Newton weight '
                                            'is finite and >= 0')
                if isinstance(W, (int, float)) and W == 1.0:
                    W = None
            w = row_weight(m, p, k)
            if w is None:
                return W
            return w if W is None else w * W

        def forward(E, p, k):
            R = list(prog(E, p, k))
            for m in range(M):
                weight(m, R[m], p, k)        # a literal W is checked now (the value is unused)
            return [*R, *[E[j][c] for j, c in D.saved]], [rho(m, R[m], p, k) for m in range(M)]

        def backward(s, p, k):
            seeds = []
            for m in range(M):
                if fs[m] is None:
                    w = row_weight(m, p, k)
                    seeds.append(s[m] if w is None else w * s[m])
                else:
                    _, pb = gsvk.vjp(lambda r, m=m: rho(m, r, p, k), s[m])
                    seeds.append(pb(1.0)[0])
            return D.vjp(sv(s), seeds, p, k=k)

        self.fwd = gsvk.Gather(forward, components=C, k=names)
        if self.fwd.in_cols[0] > P:
            raise gsvk.InvalidError(f'{what}: the program reads p[{self.fwd.in_cols[0] - 1}], the '
                                    f'payload has {P} columns')
        self.bwd = gsvk.Scatter(backward, components=C, k=names)
        self._weight, self._sv = weight, sv
        self.tan = self.hvp = self.diag = None

    def hvp_ready(self) -> None:
        if self.hvp is not None:
            return
        D, M, sv, weight = self.D, self.M, self._sv, self._weight

        def hvp(s, y, p, k):
            seeds = []
            for m in range(M):
                w = weight(m, s[m], p, k)
                seeds.append(y[m] if w is None else w * y[m])
            return D.vjp(sv(s), seeds, p, k=k)
        self.tan = gsvk.Gather(lambda E, s, p, k: D.jvp(sv(s), E, p, k=k), components=self._C,
                               k=self.names)
        self.hvp = gsvk.Scatter(hvp, components=self._C, k=self.names)

    def diag_ready(self) -> None:
        """The diagonal: per sample sqrt(W_m) dr_m/dE_e grouped by (residual,
        channel); per tap each group's sum of J w, squared, into its channel
        (taps that share a coefficient merge first: the tap is not linear)."""
        if self.diag is not None:
            return
        D, M, sv, weight, C = self.D, self.M, self._sv, self._weight, self._C
        groups = []

        def jac(s, p, k):
            vals = []
            groups.clear()
            for m, row in enumerate(D.jacobian(sv(s), p, k=k)):
                w = weight(m, s[m], p, k)
                root = None if w is None else w ** 0.5
                for ch in range(C):
                    ent = [(e, v) for e, v in row.items() if e[1] == ch]
                    if ent:
                        groups.append((ch, [e for e, _ in ent]))
                        vals += [v if root is None else root * v for _, v in ent]
            return vals

        def square(G, w, k):
            out, i = {}, 0
            for ch, ents in groups:
                t = G[i] * w[ents[0][0]]
                for q in range(1, len(ents)):
                    t = t + G[i + q] * w[ents[q][0]]
                out[ch] = t * t if ch not in out else out[ch] + t * t
                i += len(ents)
            return out
        self.diag = gsvk.Scatter(jac, components=C, tap=square, k=self.names)

    def sizes(self) -> dict:
        """Every pass's kernel, built, and its tape: (instructions,
        registers)."""
        self.hvp_ready()
        self.diag_ready()
        out = {}
        for name in ('fwd', 'bwd', 'tan', 'hvp', 'diag'):
            k = getattr(self, name)
            tape = k._tape
            out[name] = (len(tape.instrs), tape.n_reg)
        return out


def kernels(t, n_ch: int) -> _Kernels:
    """The kernels of a row system's term (rowsolve.Term) on n_ch channels:
    its weights as rowsolve.system.weight_spec binds them."""
    from .system import weight_spec
    extra, consts, weights = weight_spec(t)
    names = sorted({**t.consts, **consts})
    return _Kernels(t.residual, list(t.losses), weights, names,
                    t.payload.shape[1] + extra.shape[1], n_ch, f'term {t.name!r}')


class _Plan:
    """A term's kernels, tensors and scalars against the fit's primal."""

    def __init__(self, fit: 'Fit', t: int, term: Term):
        dev, primal = fit.dev, fit.primal
        what = f'terms[{t}]'
        C = primal.shape[-1]
        x = term.x
        if not isinstance(x, gsvk.Tensor) or x.dtype != gsvk.ENCODED or x.ndim != 2:
            raise gsvk.InvalidError(f'{what}.x: expected an (n, ndim) gsvk.ENCODED tensor')
        if x.device is not dev:
            raise gsvk.DeviceMismatchError(f'{what}.x is not on the primal\'s device')
        n = x.shape[0]
        P = 0 if term.payload is None else term.payload.shape[1]
        self.term, self.n, self.P = term, n, P
        names = self.names = tuple(sorted(term.consts))
        K = term.kernels
        if K is None:
            K = _Kernels(term.program, term.loss, term.weights, names, P, C, what)
        elif (K.names, K.P, K._C) != (names, P, C):
            raise gsvk.InvalidError(f'{what}: its kernels were built for constants {K.names}, '
                                    f'{K.P} payload columns and {K._C} channels')
        self.kernels = K
        self.D, self.M, self.n_saved, self.reads_lin = K.D, K.M, K.n_saved, K.reads_lin
        # Tensors: the saved state, each residual's rho, J v; the payload (a
        # column of zeros when the term has none) and the scalars.
        self.S = dev.empty((max(n, 1), self.n_saved))
        self.rho = dev.empty((max(n, 1), self.M))
        self.y = None
        self.pay = term.payload if term.payload is not None else dev.zeros((max(n, 1), 1))
        self.K = dev.tensor(np.array([term.consts[nm] for nm in names] or [0.0], np.float32))
        self.kw = dict(k=self.K, at={nm: i for i, nm in enumerate(names)}) if names else {}

    @property
    def fwd(self):
        return self.kernels.fwd

    @property
    def bwd(self):
        return self.kernels.bwd

    @property
    def tan(self):
        return self.kernels.tan

    @property
    def hvp(self):
        return self.kernels.hvp

    @property
    def diag(self):
        return self.kernels.diag

    def hvp_ready(self, dev) -> None:
        self.kernels.hvp_ready()
        if self.y is None:
            self.y = dev.empty((max(self.n, 1), self.M))

    def diag_ready(self) -> None:
        self.kernels.diag_ready()

    def lin_state(self) -> tuple:
        """What the saved state depends on besides the primal: the
        positions, the bases, the payload and the constants."""
        x, pay, t = self.term.x, self.pay, self.term
        bases = tuple((b.pieces.uid, b.pieces.version) + (() if b.table is None else
                                                          (b.table.uid, b.table.version))
                      for tpb in t.tpbs for b in tpb)
        return (x.uid, x.version, pay.uid, pay.version, self.K.uid, self.K.version, bases)


class Fit:
    """A primal (``(*extents, n_channels)`` float32) fitted against terms
    (module docstring). Calls return once the work is queued
    (``residuals`` and ``loss`` read back and wait)."""

    def __init__(self, primal: gsvk.Tensor, terms):
        if not isinstance(primal, gsvk.Tensor) or not primal.alive:
            raise gsvk.InvalidError('primal: expected a live gsvk.Tensor')
        if primal.dtype != _F32:
            raise gsvk.InvalidError(f'primal: dtype {primal.dtype}, expected float32')
        if primal.ndim < 2:
            raise gsvk.ShapeError(f'primal: ndim {primal.ndim}: (*extents, n_channels)')
        terms = list(terms)
        if not terms:
            raise gsvk.InvalidError('terms: empty')
        self.dev = primal.device
        self.primal = primal
        self.plans = [_Plan(self, t, term) for t, term in enumerate(terms)]
        self._lin = None
        self._nonlinear = any(p.reads_lin and p.n for p in self.plans)
        self._sum = gsvk.Map(lambda r, k: ([], r), k=('hi', 'lo'), sum=('hi', 'lo'))
        self._parts = self.dev.zeros((2 * len(self.plans),))
        self._loss_out = None
        self._caps = weakref.WeakSet()           # captures that saw this fit's first call
        self._lin_caps = weakref.WeakSet()       # captures whose block linearised it

    # ---- public ----------------------------------------------------------------------------
    @property
    def terms(self):
        return [p.term for p in self.plans]

    def set_consts(self, term: int, **values) -> None:
        """Change term ``term``'s constants (k.name values); no recompile."""
        p = self.plans[term]
        unknown = sorted(set(values) - set(p.term.consts))
        if unknown:
            raise gsvk.InvalidError(f'terms[{term}]: no constants {unknown}; it has '
                                    f'{sorted(p.term.consts)}')
        p.term.consts.update({n: float(v) for n, v in values.items()})
        p.K.write(np.array([p.term.consts[nm] for nm in p.names] or [0.0], np.float32))

    def residuals(self) -> list[np.ndarray]:
        """Each term's residuals at the current primal, (n, n_residuals)
        float32 in its x order; a masked sample reads NaN."""
        if self.dev.capturing:
            raise gsvk.InvalidError('fit.residuals: a host transfer inside a capture would run '
                                    'out of order')
        self._forwards()
        self._set_lin()
        out = []
        for p in self.plans:
            r = p.S.numpy()[:p.n, :p.M] if p.n else np.zeros((0, p.M), np.float32)
            if p.n:
                r[np.isnan(p.term.x.numpy()['frac']).any(axis=1)] = np.nan
            out.append(r)
        return out

    def loss(self, out: gsvk.Tensor | None = None):
        """sum rho(r) over every term, sample and residual at the current
        primal: the forwards (unless their inputs are unchanged since the
        last), then double-float sums on the GPU, the same bits for the same
        residuals. Returns a float; with ``out``, a (2,) float32 tensor, it
        writes (hi, lo), the loss being hi + lo, and returns out without
        waiting (inside a capture, pass out)."""
        if out is None:
            if self.dev.capturing:
                raise gsvk.InvalidError('fit.loss() inside a capture: pass out=, a (2,) tensor')
            if self._loss_out is None:
                self._loss_out = self.dev.zeros((2,))
            dst = self._loss_out
        else:
            if not isinstance(out, gsvk.Tensor) or out.device is not self.dev \
                    or out.dtype != _F32 or out.shape != (2,):
                raise gsvk.ShapeError('out: expected a (2,) float32 tensor on the fit\'s device')
            dst = out
        stale = self._lin != self._lin_state()
        self._captured(not stale)
        if stale:
            self._forwards()
            self._set_lin()
        for t, p in enumerate(self.plans):
            if p.n:
                self._sum([], [p.rho], k=self._parts, at={'hi': 2 * t, 'lo': 2 * t + 1})
        self._sum([], [self._parts], k=dst, at={'hi': 0, 'lo': 1})
        if out is not None:
            return out
        hi, lo = dst.numpy().astype(np.float64)
        return float(hi + lo)

    def gradient(self, out: gsvk.Tensor, accumulate: bool = True) -> gsvk.Tensor:
        """``out (+)= d loss / d primal`` (J^T psi, psi = rho'(r))."""
        self._check_out(out, 'out')
        self._captured(False)
        self._forwards()
        self._set_lin()
        self._scatters(out, accumulate, lambda p: (p.bwd, [p.S, p.pay]))
        return out

    def hvp(self, v: gsvk.Tensor, out: gsvk.Tensor, accumulate: bool = True) -> gsvk.Tensor:
        """``out (+)= J^T W J v``: J at the last forward's primal (the forwards
        run first if a term reads its saved state and an input moved)."""
        self._check_out(v, 'v', read_only=True)
        self._check_out(out, 'out')
        if out.aliases(v):
            raise gsvk.InvalidError('out: must not be v')
        for p in self.plans:
            p.hvp_ready(self.dev)
        relin = self._nonlinear and self._lin != self._lin_state()
        self._captured(self._nonlinear and not relin)
        if relin:
            self._forwards()
            self._set_lin()
        for p in self.plans:
            if p.n:
                p.tan(p.term.tpbs, p.term.x, v, [p.y], ins=[p.S, p.pay], **p.kw)
        self._scatters(out, accumulate, lambda p: (p.hvp, [p.S, p.y, p.pay]))
        return out

    def diagonal(self, out: gsvk.Tensor, accumulate: bool = True) -> gsvk.Tensor:
        """``out (+)= diag(J^T W J)``: per coefficient the sum over samples
        and residuals of W (dr/dc_i)^2, at the same J as hvp."""
        self._check_out(out, 'out')
        for p in self.plans:
            p.diag_ready()
        relin = self._nonlinear and self._lin != self._lin_state()
        self._captured(self._nonlinear and not relin)
        if relin:
            self._forwards()
            self._set_lin()
        self._scatters(out, accumulate, lambda p: (p.diag, [p.S, p.pay]))
        return out

    # ---- passes ------------------------------------------------------------------------------
    def _forwards(self) -> None:
        for p in self.plans:
            if p.n:
                p.fwd(p.term.tpbs, p.term.x, self.primal, [p.S, p.rho], ins=[p.pay], **p.kw)

    def _scatters(self, out, accumulate: bool, which) -> None:
        first = not accumulate
        for p in self.plans:
            if not p.n:
                continue
            prog, ins = which(p)
            prog(p.term.tpbs, p.term.x, out, ins=ins, accumulate=not first, **p.kw)
            first = False
        if first:                                    # no samples at all: out = 0
            out.zero()

    # ---- linearisation and capture --------------------------------------------------------------
    def _lin_state(self) -> tuple:
        return (self.primal.uid, self.primal.version) + tuple(p.lin_state() for p in self.plans)

    def _set_lin(self) -> None:
        """The forwards just issued are the linearisation; inside a capture,
        each replay sets it again (after_replay)."""
        self._lin = self._lin_state()
        cap = self.dev.current_capture
        if cap is not None and cap not in self._lin_caps:
            self._lin_caps.add(cap)
            cap.after_replay(self._replayed)

    def _replayed(self) -> None:
        self._lin = self._lin_state()

    def _captured(self, assumes_current: bool) -> None:
        """Inside a capture, the first call on this fit decides what a replay
        checks: if it took the saved state as current, a replay runs the
        forwards first when the inputs moved since (before_replay)."""
        cap = self.dev.current_capture
        if cap is None or cap in self._caps:
            return
        self._caps.add(cap)
        if assumes_current:
            cap.before_replay(self._replay_relinearise)

    def _replay_relinearise(self) -> None:
        if self._lin != self._lin_state():
            self._forwards()
            self._lin = self._lin_state()

    def _check_out(self, t, what: str, read_only: bool = False) -> None:
        if not isinstance(t, gsvk.Tensor):
            raise gsvk.InvalidError(f'{what}: expected gsvk.Tensor, got {type(t).__name__}')
        if t.device is not self.dev:
            raise gsvk.DeviceMismatchError(f'{what} is on device {t.device.index}')
        if t.dtype != _F32 or t.shape != self.primal.shape:
            raise gsvk.ShapeError(f'{what}: {t.shape} {t.dtype}, expected the primal\'s '
                                  f'{self.primal.shape} float32')
        if not read_only and t.aliases(self.primal):
            raise gsvk.InvalidError(f'{what}: must not be the primal')
