"""Residual blocks: a program over a jet at world positions, bound to a
space on a device as a rowsolve.fit.Term."""

from __future__ import annotations

import numpy as np

import gsvk

from . import fit

__all__ = ['Term', 'cell_samples']


class Term:
    """A residual block (DESIGN.md §2): ``program(E, p, k) -> [residuals]``
    at world positions ``x``, the loss ``Σ ρ(r)``: ``½ r²`` unless ``loss``
    says otherwise.

    jet     : the derivatives the program reads, each a tuple of axes: ``()``
              the value, ``(1,)`` ∂/∂x₁, ``(1, 1)`` ∂²/∂x₁², ``(0, 2)``
              mixed. ``E[j][c]`` is derivative ``j`` of channel ``c``.
    x       : world positions, ``(n, ndim)``.
    payload : per-sample data, ``(n, P)``, read as ``p[i]``; or None.
    consts  : ``{name: value}`` read as ``k.name``. Weight a term here
              (``k.w``): a change needs no recompile.
    loss    : each residual's loss, as fit.Term's: ``loss(r, p, k) -> rho``
              or ``(rho, W)``, one for every residual or a list (None for
              ``½ r²``); :mod:`rowsolve.losses` has the wrapped Gaussian and
              the cosine. Weight a lossy residual by scaling r (and a
              wrapped one's period with it): the default W = 1 assumes ρ is
              normalised to ``½ r²`` at 0.

    A term is a specification: the solver binds it to each space it needs
    (:meth:`bind`), with its samples sorted by cell once.
    """

    def __init__(self, program, x, *, jet=((),), payload=None, consts=None, name=None,
                 loss=None):
        x = np.asarray(x, np.float64)
        if x.ndim != 2 or x.shape[0] < 1:
            raise ValueError(f'Term: x must be (n >= 1, ndim), got shape {x.shape}')
        jet = [tuple(int(a) for a in j) for j in jet]
        if not jet:
            raise ValueError('Term: the jet needs at least one entry')
        for j in jet:
            if any(not 0 <= a < x.shape[1] for a in j):
                raise ValueError(f'Term: jet entry {j} names an axis outside 0..{x.shape[1] - 1}')
        if payload is not None:
            payload = np.asarray(payload, np.float64)
            if payload.ndim == 1:
                payload = payload[:, None]
            if payload.ndim != 2 or payload.shape[0] != x.shape[0]:
                raise ValueError(f'Term: payload must be (n={x.shape[0]}, P), got '
                                 f'{payload.shape}')
        self.program, self.x, self.jet, self.payload = program, x, jet, payload
        self.consts = dict(consts or {})
        self.name = name
        self.loss = loss
        self._order = {}

    @property
    def n(self) -> int:
        return self.x.shape[0]

    @property
    def ndim(self) -> int:
        return self.x.shape[1]

    def order(self, space: gsvk.Space, dev: gsvk.Device) -> np.ndarray:
        """The samples' permutation into cell order on ``space`` (by a gsvk
        sort plan), computed once per device and space."""
        key = (dev, id(space))
        perm = self._order.get(key)
        if perm is None:
            axes, _ = space.on(dev)
            plan = gsvk.sort_plan(axes, dev.tensor(self.x.astype(np.float32)))
            perm = self._order[key] = plan.sample_indices.numpy().astype(np.int64)
        return perm

    def bind(self, space: gsvk.Space, dev: gsvk.Device, order: np.ndarray | None = None
             ) -> fit.Term:
        """This term on ``space``: one tpb per jet entry (``space.dx``
        chains, sharing the positions), the positions encoded on ``space``'s
        knot vectors in ``order`` (default: none), the payload alike."""
        if space.ndim != self.ndim:
            raise ValueError(f'Term: {self.ndim}D positions on a {space.ndim}D space')
        tpbs = []
        for j in self.jet:
            s = space
            for a in j:
                s = s.dx(a)
            tpbs.append(s.on(dev)[1])
        x = self.x if order is None else self.x[order]
        axes, _ = space.on(dev)
        xw = dev.tensor(x.astype(np.float32))
        enc = dev.empty(x.shape, gsvk.ENCODED)
        gsvk.encode(axes, xw, enc)
        pay = None
        if self.payload is not None:
            pay = dev.tensor((self.payload if order is None else self.payload[order])
                             .astype(np.float32))
        return fit.Term(tpbs, self.program, enc, pay, self.consts, self.loss)

    def __repr__(self):
        return f'Term({self.name or "unnamed"}, n={self.n}, jet={self.jet})'


def _cells(space: gsvk.Space):
    """Per axis, the finite intervals of non-zero width: (lo, hi) arrays."""
    out = []
    for s in space:
        b = np.asarray(s.kv.base)
        lo, hi = b[:-1], b[1:]
        keep = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
        out.append((lo[keep], hi[keep]))
    return out


def cell_samples(field, k: int = 1, seed: int = 0, cells=None) -> np.ndarray:
    """``k`` world positions in every cell of ``field``'s unknown space
    (finite intervals of non-zero width on each axis), a Latin hypercube
    per cell: on each axis the cell is cut into ``k`` strata and each point
    takes a different one. ``cells``, ``(m, ndim)`` integer indices into
    those intervals, restricts them to a set of cells (a lumen, say), in the
    order given; by default every cell, cell-major. A term over them, as a
    quadrature of its cells, weights its residuals by ``1/√k``."""
    k = int(k)
    if k < 1:
        raise ValueError(f'cell_samples: k must be at least 1, got {k}')
    rng = np.random.default_rng(seed)
    edges = _cells(field.space)
    counts = [len(lo) for lo, _ in edges]
    if cells is None:
        idx = np.indices(counts).reshape(len(counts), -1).T             # (n_cells, ndim)
    else:
        idx = np.asarray(cells, np.int64)
        if idx.ndim != 2 or idx.shape[1] != len(counts) or (idx < 0).any() \
                or (idx >= np.array(counts)).any():
            raise ValueError(f'cell_samples: cells must be (m, {len(counts)}) indices below '
                             f'{counts}')
    n_cells = len(idx)
    out = np.empty((n_cells, k, len(counts)))
    for d, (lo, hi) in enumerate(edges):
        strata = np.argsort(rng.random((n_cells, k)), axis=1)        # a permutation per cell
        u = (strata + rng.random((n_cells, k))) / k
        a, w = lo[idx[:, d]], (hi - lo)[idx[:, d]]
        out[:, :, d] = a[:, None] + u * w[:, None]
    return out.reshape(-1, len(counts))
