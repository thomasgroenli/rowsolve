"""Float64 oracle of one bound term (the former gsvk.reference.fit_term),
on gsvk's public API: each sample's residuals, losses (rho, psi, W) and
nonzero dr_m/dE_e from a host evaluation of a gather program
(gsvk.reference.gather; psi by gsvk.vjp, J by gsvk.Derivatives), then the
passes assembled independently over the stencil walk."""

from __future__ import annotations

import numpy as np

import gsvk
from gsvk import reference as ref


def _split(v):
    if isinstance(v, (tuple, list)):
        return v[0], v[1]
    return v, None


def walk(tpbs, ops, strides, tables, x, extents):
    """(rows, combos): the unmasked samples; per combo the primal offset in
    channel rows and {j: tpb j's weight} over those rows (float64)."""
    ndim = x.shape[1]
    pstride = np.cumprod((1,) + tuple(extents)[::-1][:-1])[::-1]
    rows = np.nonzero(~np.isnan(x['frac']).any(axis=1))[0]
    frac = x['frac'][rows].astype(np.float64)
    ix = x['interval'][rows].astype(np.int64)
    orders = [np.asarray(c).shape[1] for c in tpbs[ops[0]]]

    def weight(c, idx, d):
        p = np.asarray(c, np.float64)[np.mod(ix[:, d], c.shape[0]), idx]
        r = p[:, -1]
        for kk in range(p.shape[1] - 2, -1, -1):
            r = r * frac[:, d] + p[:, kk]
        return r
    combos = []
    for combo in np.ndindex(*orders):
        prim = np.zeros(len(rows), np.int64)
        w = {j: np.ones(len(rows)) for j in ops}
        for d in range(ndim):
            tb, idx = np.asarray(tables[d]), combo[d]
            s = ix[:, d] * strides[d] + tb[np.mod(ix[:, d], tb.shape[0]), idx]
            prim += np.mod(s, extents[d]) * pstride[d]
            for j in ops:
                w[j] = w[j] * weight(np.asarray(tpbs[j][d]), idx, d)
        combos.append((prim, w))
    return rows, combos


def fit_term(tpbs, strides, tables, x_encoded, primal, program, payload=None, consts=None,
             v=None, diagonal=False, loss=None):
    """Dict: ``residuals`` (n, M; NaN for a masked row), ``loss`` (sum rho),
    ``gradient`` (J^T psi), with ``v`` ``hvp`` (J^T W J v), with
    ``diagonal`` ``diagonal`` (diag(J^T W J)), shaped like primal."""
    x = np.asarray(x_encoded)
    n = x.shape[0]
    primal = np.asarray(primal)
    C = primal.shape[-1]
    consts = dict(consts or {})
    names = tuple(sorted(consts))
    pay = np.zeros((n, 1), np.float32) if payload is None else np.asarray(payload)
    D = gsvk.Derivatives(program)
    M, jet = D.n_outputs, D.jet
    fs = [None] * M if loss is None else [loss] * M if callable(loss) else list(loss)
    entries = []                                    # (m, e) of each J value, in order

    def full(E, p, k):
        R = list(program(E, p, k))
        rho, psi, W = [], [], []
        for m, r in enumerate(R):
            if fs[m] is None:
                rho.append(0.5 * (r * r))
                psi.append(r)
                W.append(1.0)
            else:
                val, pb = gsvk.vjp(lambda rr, m=m: _split(fs[m](rr, p, k))[0], r)
                rho.append(val)
                psi.append(pb(1.0)[0])
                w = _split(fs[m](r, p, k))[1]
                W.append(1.0 if w is None else w)
        entries.clear()
        J = []
        for m, row in enumerate(D.jacobian([E[j][c] for j, c in D.saved], p, k=k)):
            for e, val in sorted(row.items()):
                entries.append((m, jet.index(e)))
                J.append(val)
        return R + rho + psi + W + (J or [0.0 * R[0]])
    g = gsvk.Gather(full, components=C, k=names)
    host = [[gsvk.Basis1D(c, s, t) for c, s, t in zip(tpb, strides, tables)] for tpb in tpbs]
    out = ref.gather(g, host, x, primal, ins=[pay], k=consts)[0]
    rows, combos = walk(tpbs, sorted({j for j, _ in jet}), strides, tables, x, primal.shape[:-1])
    R, rho, psi, W = (out[rows, i * M:(i + 1) * M] for i in range(4))
    JE = np.zeros((len(rows), M, len(jet)))
    Jv = [out[rows, 4 * M + i] for i in range(len(entries))]
    for i, (m, e) in enumerate(entries):
        JE[:, m, e] = Jv[i]
    pflat = primal.astype(np.float64).reshape(-1, C)

    def JT(seeds):
        """Per jet entry sum_m seeds_m dr_m/dE_e over the nonzero entries
        only: a NaN seed reaches the entries its residual depends on."""
        G = np.zeros((len(rows), len(jet)))
        for i, (m, e) in enumerate(entries):
            G[:, e] += seeds[:, m] * Jv[i]
        return G

    def jet_of(flat):
        Ev = np.zeros((len(rows), len(jet)))
        for prim, w in combos:
            for e, (j, c) in enumerate(jet):
                Ev[:, e] += w[j] * flat[prim, c]
        return Ev

    def scatter(G):
        acc = np.zeros_like(pflat)
        for prim, w in combos:
            for e, (j, c) in enumerate(jet):
                np.add.at(acc[:, c], prim, w[j] * G[:, e])
        return acc.reshape(primal.shape)
    residuals = np.full((n, M), np.nan)
    residuals[rows] = R
    res = dict(residuals=residuals, loss=float(rho.sum()), gradient=scatter(JT(psi)))
    if v is not None:
        Ev = jet_of(np.asarray(v, np.float64).reshape(-1, C))
        y = np.zeros((len(rows), M))
        for i, (m, e) in enumerate(entries):
            y[:, m] += Jv[i] * Ev[:, e]
        res['hvp'] = scatter(JT(W * y))
    if diagonal:
        ncoef = pflat.size
        dg = np.zeros(ncoef)
        local = np.arange(len(rows), dtype=np.int64)
        for m in range(M):
            keys, vals = [], []
            for prim, w in combos:
                for c in range(C):
                    val = np.zeros(len(rows))
                    for e, (j, ce) in enumerate(jet):
                        if ce == c:
                            val += JE[:, m, e] * w[j]
                    keys.append(local * ncoef + prim * C + c)
                    vals.append(val)
            u, inv = np.unique(np.concatenate(keys), return_inverse=True)
            d = np.bincount(inv, np.concatenate(vals))     # dr_m/dc_i per (sample, i)
            dg += np.bincount(u % ncoef, W[u // ncoef, m] * d * d, minlength=ncoef)
        res['diagonal'] = dg.reshape(primal.shape)
    return res
