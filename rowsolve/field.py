"""The unknown: a tensor-product spline with channels, and its levels."""

from __future__ import annotations

import numpy as np

import gsvk

__all__ = ['Field']


class Field:
    """A tensor-product spline with ``n_ch`` channels: the unknown of a solve,
    with its levels, coarsest first (DESIGN.md §2).

    From coarse knot vectors::

        Field(kvs=[kv_0, ...], order=4, levels=4, n_ch=3)

    builds B-splines of ``order`` (one per axis, or a sequence) on
    ``kv.refine(l)`` for ``l < levels``: nested by construction, the last
    level the finest. ``Field(spaces=[A_0, ..., A_L], n_ch=…)`` takes a
    hand-made hierarchy, coarsest first.

    ``top``: the unknown's space when it is not the finest B-spline level
    (an I-spline on the same knots, say); the B-spline levels then serve
    the preconditioner only (§4.2).
    """

    def __init__(self, kvs=None, order=4, levels: int = 1, n_ch: int = 1, *,
                 spaces=None, top=None):
        if (kvs is None) == (spaces is None):
            raise ValueError('Field: give either kvs (with order and levels) or spaces')
        n_ch = int(n_ch)
        if n_ch < 1:
            raise ValueError(f'Field: n_ch must be at least 1, got {n_ch}')
        if spaces is None:
            kvs = [kv if isinstance(kv, gsvk.KnotVector) else gsvk.KnotVector(kv) for kv in kvs]
            orders = list(order) if np.iterable(order) else [order] * len(kvs)
            if len(orders) != len(kvs):
                raise ValueError(f'Field: {len(orders)} orders for {len(kvs)} axes')
            levels = int(levels)
            if levels < 1:
                raise ValueError(f'Field: levels must be at least 1, got {levels}')
            spaces = [gsvk.Space([gsvk.bspline(kv.refine(lv), o) for kv, o in zip(kvs, orders)])
                      for lv in range(levels)]
        spaces = list(spaces)
        if not spaces or not all(isinstance(s, gsvk.Space) for s in spaces):
            raise TypeError('Field: spaces must be a non-empty list of gsvk.Space')
        ndim = spaces[0].ndim
        if any(s.ndim != ndim for s in spaces):
            raise ValueError('Field: every level needs the same number of axes')
        if top is not None:
            if not isinstance(top, gsvk.Space) or top.ndim != ndim:
                raise TypeError(f'Field: top must be a gsvk.Space with {ndim} axes')
            for d, (a, b) in enumerate(zip(top, spaces[-1])):
                if (a.kv.base[0], a.kv.base[-1]) != (b.kv.base[0], b.kv.base[-1]):
                    raise ValueError(f'Field: top and the finest level end differently on '
                                     f'axis {d}')
        self.levels = spaces
        self.top = top
        self.n_ch = n_ch

    @property
    def space(self) -> gsvk.Space:
        """The unknown's space: ``top`` if given, else the finest level."""
        return self.top if self.top is not None else self.levels[-1]

    @property
    def ndim(self) -> int:
        return self.space.ndim

    @property
    def shape(self) -> tuple:
        """The coefficient tensor's shape, ``(*space.shape, n_ch)``."""
        return (*self.space.shape, self.n_ch)

    def __repr__(self):
        return (f'Field(shape={self.shape}, levels={[s.shape for s in self.levels]}'
                + (', top' if self.top is not None else '') + ')')
