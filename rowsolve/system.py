"""The row system: rowsolve's statement of one objective (docs/ROWSYSTEM.md §2).

A :class:`RowSystem` is the space the solution must lie in and the terms of
the objective, held as plain arrays: a dict in memory, an npz file on disk,
and its hash the experiment's identity::

    system = RowSystem(space, n_ch, [Term(...), ...])
    system.save('system.npz')
    same = RowSystem.load('system.npz')
    assert same.hash() == system.hash()

The objective is ``Σ_terms Σ_i Σ_m w_im ρ_m(r_im)``: each term's residual
program gives M residuals per row, each residual's loss ρ (½r² by default)
is multiplied by its row weight w, and the Gauss–Newton weight is w·W.
rowsolve knows nothing of what the rows mean.
"""

from __future__ import annotations

import hashlib

import numpy as np

import gsvk
from gsvk.program import ISA

__all__ = ['FORMAT', 'RowSystem', 'Term']

FORMAT = 'rowsystem/1'
#: Constants a term may not name: the bound term's weight scalars.
RESERVED = 'row_weight'
_MAX_K = 16                       # gsvk's scalars per program
_PROGRAM_KEYS = ('isa', 'opnames', 'op', 'args', 'lits', 'outs', 'single', 'params', 'names',
                 'scalars')


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.array(a)
    a.flags.writeable = False
    return a


def _program(p, kinds, what: str) -> gsvk.Program:
    if not isinstance(p, gsvk.Program):
        raise TypeError(f'{what}: a gsvk.Program, got {type(p).__name__}')
    if p.params != kinds:
        raise ValueError(f'{what}: parameters {list(p.params)}, expected {list(kinds)}')
    return p


def _smallest(w: np.ndarray) -> np.ndarray:
    """The weight at the smallest shape that holds it: a column that is the
    same for every row, a row that is the same for every residual."""
    if w.shape[0] > 1 and (w == w[:1]).all():
        w = w[:1]
    if w.shape[1] > 1 and (w == w[:, :1]).all():
        w = w[:, :1]
    return w


class Term:
    """One term of a row system: n rows at positions ``x``, M residuals each.

    name     : the term's name, unique in its system
    x        : (n, ndim) positions in the space's coordinates; a NaN position
               masks its row
    residual : a gsvk.Program ``(E, p, k) -> M residuals``, kinds
               ('basis', 'row'): ``E[j][c]`` is slot j on channel c, ``p`` the
               row's payload, ``k`` the constants
    slots    : each slot's derivative, a tuple of axes (``()`` the value,
               ``(1,)`` ∂/∂x₁, ``(1, 1)`` ∂²/∂x₁², ``(0, 2)`` a mixed one)
    payload  : (n, P) per-row data, read as ``p[i]``; None for none
    loss     : None (½r² for every residual), a gsvk.Program ``(r, p, k) ->
               ρ | (ρ, W)``, kinds ('value', 'row'), for every residual, or a
               list with one per residual (None for ½r²)
    consts   : {name: value}, read as ``k.name``
    weight   : the row weights, (1, 1), (n, 1), (1, M) or (n, M) (a number
               is (1, 1)): finite and >= 0; 0 turns a residual off
    """

    def __init__(self, name, x, residual, *, slots=((),), payload=None, loss=None, consts=None,
                 weight):
        self.name = str(name)
        what = f'Term {self.name!r}'
        x = np.asarray(x, np.float64)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(f'{what}: x must be (n >= 1, ndim), got shape {x.shape}')
        n = x.shape[0]
        self.residual = _program(residual, ('basis', 'row'), f'{what}: residual')
        M = self.residual.n_outputs
        slots = [tuple(int(a) for a in s) for s in slots]
        if not slots:
            raise ValueError(f'{what}: at least one slot')
        for s in slots:
            if any(not 0 <= a < x.shape[1] for a in s):
                raise ValueError(f'{what}: slot {s} names an axis outside 0..{x.shape[1] - 1}')
        if payload is None:
            payload = np.zeros((n, 0))
        payload = np.asarray(payload, np.float64)
        if payload.ndim == 1:
            payload = payload[:, None]
        if payload.ndim != 2 or payload.shape[0] != n:
            raise ValueError(f'{what}: payload must be (n={n}, P), got shape {payload.shape}')
        if loss is None or isinstance(loss, gsvk.Program):
            losses = [loss] * M
        else:
            losses = list(loss)
            if len(losses) != M:
                raise ValueError(f'{what}: {len(losses)} losses for {M} residuals')
        losses = [None if f is None else _program(f, ('value', 'row'), f'{what}: loss {m}')
                  for m, f in enumerate(losses)]
        consts = {str(k): float(v) for k, v in (consts or {}).items()}
        for k_ in consts:
            if not k_.isidentifier() or k_.startswith('_') or k_.startswith(RESERVED):
                raise ValueError(f'{what}: constant {k_!r}: an identifier, not starting with '
                                 f"'_' or {RESERVED!r}")
        P = payload.shape[1]
        reads = [self.residual] + [f for f in losses if f is not None]
        for prog in reads:
            cols = prog.reads(1)
            if cols and cols[-1] >= P:
                raise ValueError(f'{what}: a program reads p[{cols[-1]}]; the payload has {P} '
                                 'columns')
            missing = sorted(set(prog.scalars) - set(consts))
            if missing:
                raise ValueError(f'{what}: a program reads k.{missing[0]}, not among the '
                                 f'constants {sorted(consts)}')
        used = {j for j, _ in self.residual.reads(0)}
        if used and max(used) >= len(slots):
            raise ValueError(f'{what}: the residual reads E[{max(used)}]; the term has '
                             f'{len(slots)} slots')
        if not self.residual.reads(0):
            raise ValueError(f'{what}: the residual reads no E[j][c]')
        w = np.asarray(weight, np.float64)
        if w.ndim == 0:
            w = w.reshape(1, 1)
        if w.ndim != 2 or w.shape[0] not in (1, n) or w.shape[1] not in (1, M):
            raise ValueError(f'{what}: weight must be (1, 1), (n, 1), (1, M) or (n, M) with '
                             f'n={n}, M={M}; got shape {w.shape}')
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError(f'{what}: weights must be finite and >= 0')
        n_k = len(consts) + (w.shape[1] if w.shape[0] == 1 else 0)
        if n_k > _MAX_K:
            raise ValueError(f'{what}: {n_k} scalars (constants and weights), at most {_MAX_K}')
        self.x = _frozen(x)
        self.slots = tuple(slots)
        self.payload = _frozen(payload)
        self.losses = tuple(losses)
        self.consts = dict(sorted(consts.items()))
        self.weight = _frozen(_smallest(w))

    @property
    def n(self) -> int:
        return self.x.shape[0]

    @property
    def ndim(self) -> int:
        return self.x.shape[1]

    @property
    def n_residuals(self) -> int:
        return self.residual.n_outputs

    def __repr__(self):
        return (f'Term({self.name!r}, n={self.n}, M={self.n_residuals}, slots={list(self.slots)}, '
                f'weight {self.weight.shape})')

    # ---- as data ----------------------------------------------------------------------------
    def arrays(self) -> dict:
        S = max([1] + [len(s) for s in self.slots])
        slots = np.full((len(self.slots), S), -1, np.int32)
        for j, s in enumerate(self.slots):
            slots[j, :len(s)] = s
        progs, index = [], []
        for f in self.losses:
            if f is None:
                index.append(-1)
                continue
            if f not in progs:
                progs.append(f)
            index.append(progs.index(f))
        out = {'name': np.array(self.name), 'x': np.array(self.x),
               'payload': np.array(self.payload), 'slots': slots,
               'loss': np.array(index, np.int64), 'n_losses': np.array(len(progs), np.int64),
               'consts/names': np.array(list(self.consts), dtype=f'<U{max([1] + [len(k) for k in self.consts])}'),
               'consts/values': np.array(list(self.consts.values()), np.float64),
               'weight': np.array(self.weight)}
        out.update({f'residual/{k}': v for k, v in self.residual.arrays().items()})
        for q, f in enumerate(progs):
            out.update({f'losses/{q}/{k}': v for k, v in f.arrays().items()})
        return out

    @classmethod
    def from_arrays(cls, a: dict, what: str = 'Term') -> 'Term':
        def prog(prefix):
            return gsvk.Program.from_arrays({k: a[f'{prefix}/{k}'] for k in _PROGRAM_KEYS})
        n_losses = int(a['n_losses'])
        progs = [prog(f'losses/{q}') for q in range(n_losses)]
        index = [int(i) for i in np.asarray(a['loss']).reshape(-1)]
        if any(not -1 <= i < n_losses for i in index):
            raise ValueError(f'{what}: loss index {index}')
        slots = [tuple(int(v) for v in row if v >= 0) for row in np.asarray(a['slots'])]
        names = [str(s) for s in np.asarray(a['consts/names']).reshape(-1)]
        values = np.asarray(a['consts/values'], np.float64).reshape(-1)
        if len(names) != len(values):
            raise ValueError(f'{what}: {len(names)} constant names, {len(values)} values')
        return cls(str(np.asarray(a['name'])), a['x'], prog('residual'), slots=slots,
                   payload=a['payload'], loss=[None if i < 0 else progs[i] for i in index],
                   consts=dict(zip(names, values.tolist())), weight=a['weight'])


class RowSystem:
    """The space the solution must lie in and the objective's terms
    (module docstring; docs/ROWSYSTEM.md §2). Immutable once built.

    space : the gsvk.Space of the solution (its Space1D for every axis, in
            full: the experiment's space)
    n_ch  : the solution's channels
    terms : the :class:`Term` s, names unique
    """

    def __init__(self, space, n_ch: int, terms):
        if not isinstance(space, gsvk.Space):
            raise TypeError(f'RowSystem: space must be a gsvk.Space, got {type(space).__name__}')
        n_ch = int(n_ch)
        if n_ch < 1:
            raise ValueError(f'RowSystem: n_ch must be at least 1, got {n_ch}')
        terms = tuple(terms)
        if not terms or not all(isinstance(t, Term) for t in terms):
            raise TypeError('RowSystem: terms must be a non-empty list of rowsolve.Term')
        names = [t.name for t in terms]
        if len(set(names)) != len(names):
            raise ValueError(f'RowSystem: term names repeat: {names}')
        for t in terms:
            if t.ndim != space.ndim:
                raise ValueError(f'RowSystem: term {t.name!r} has {t.ndim}D positions on a '
                                 f'{space.ndim}D space')
            chans = {c for _, c in t.residual.reads(0)}
            if max(chans) >= n_ch:
                raise ValueError(f'RowSystem: term {t.name!r} reads channel {max(chans)}; the '
                                 f'solution has {n_ch}')
        self._space, self._n_ch, self._terms = space, n_ch, terms
        self._arrays = None
        self._hash = None

    @property
    def space(self) -> gsvk.Space:
        return self._space

    @property
    def n_ch(self) -> int:
        return self._n_ch

    @property
    def terms(self) -> tuple:
        return self._terms

    @property
    def shape(self) -> tuple:
        """The solution's coefficient tensor, ``(*space.shape, n_ch)``."""
        return (*self._space.shape, self._n_ch)

    def __repr__(self):
        return (f'RowSystem(shape={self.shape}, terms={[t.name for t in self._terms]}, '
                f'hash={self.hash()[:12]})')

    # ---- as data ----------------------------------------------------------------------------
    def arrays(self) -> dict:
        """The system as a flat dict of numpy arrays (docs/ROWSYSTEM.md §2.1):
        numeric or fixed-width unicode, so it saves to npz and loads without
        pickle."""
        if self._arrays is None:
            out = {'format': np.array(FORMAT), 'isa': np.array(ISA, np.int64),
                   'n_ch': np.array(self._n_ch, np.int64),
                   'n_terms': np.array(len(self._terms), np.int64)}
            out.update({f'space/{k}': v for k, v in self._space.arrays().items()})
            for i, t in enumerate(self._terms):
                out.update({f'term/{i}/{k}': v for k, v in t.arrays().items()})
            for v in out.values():
                v.flags.writeable = False
            self._arrays = out
        return dict(self._arrays)

    @classmethod
    def from_arrays(cls, arrays) -> 'RowSystem':
        """The system of :meth:`arrays`' dict, or of an npz file's."""
        a = {k: np.asarray(arrays[k]) for k in arrays.keys()}
        fmt = str(a.get('format', ''))
        if fmt != FORMAT:
            raise ValueError(f'RowSystem.from_arrays: format {fmt!r}; this rowsolve reads '
                             f'{FORMAT!r}')
        isa = int(a['isa'])
        if isa > ISA:
            raise ValueError(f'RowSystem.from_arrays: written for gsvk instruction set {isa}; '
                             f'this gsvk knows up to {ISA}')
        space = gsvk.Space.from_arrays({k[6:]: v for k, v in a.items() if k.startswith('space/')})
        terms = []
        for i in range(int(a['n_terms'])):
            pre = f'term/{i}/'
            terms.append(Term.from_arrays({k[len(pre):]: v for k, v in a.items()
                                           if k.startswith(pre)}, f'term {i}'))
        system = cls(space, int(a['n_ch']), terms)
        known = set(system.arrays())
        extra = sorted(set(a) - known)
        if extra:
            raise ValueError(f'RowSystem.from_arrays: keys this format does not have: {extra[:5]}')
        return system

    def save(self, path) -> None:
        """Write the system to an npz file (compressed)."""
        np.savez_compressed(path, **self.arrays())

    @classmethod
    def load(cls, path) -> 'RowSystem':
        with np.load(path, allow_pickle=False) as f:
            return cls.from_arrays({k: f[k] for k in f.files})

    def hash(self) -> str:
        """SHA-256 over the arrays, in key order: each key's name, dtype,
        shape and bytes. The same system has the same hash in memory and
        loaded from its file."""
        if self._hash is None:
            h = hashlib.sha256()
            for k, v in sorted(self.arrays().items()):
                v = np.ascontiguousarray(v)
                h.update(k.encode())
                h.update(v.dtype.str.encode())
                h.update(repr(v.shape).encode())
                h.update(v.tobytes())
            self._hash = h.hexdigest()
        return self._hash

    # ---- limits -----------------------------------------------------------------------------
    def check(self) -> dict:
        """Compile every term's passes as the solver will (the forward
        gather, the gradient's scatter, the hvp's tangent gather and scatter,
        the diagonal's scatter) without a device, and return each term's
        tape sizes. Raises past a kernel's limit."""
        from .fit import kernels
        return {t.name: kernels(t, self._n_ch).sizes() for t in self._terms}


def weight_spec(t: Term):
    """How a bound term reads its weights: (payload columns appended, scalar
    constants added, the per-residual ``weights`` list of rowsolve.fit.Term)."""
    M, w = t.n_residuals, t.weight
    P = t.payload.shape[1]
    if w.shape[0] == 1:
        if w.shape[1] == 1:
            return np.zeros((t.n, 0)), {RESERVED: float(w[0, 0])}, [('k', RESERVED)] * M
        consts = {f'{RESERVED}_{m}': float(w[0, m]) for m in range(M)}
        return np.zeros((t.n, 0)), consts, [('k', f'{RESERVED}_{m}') for m in range(M)]
    if w.shape[1] == 1:
        return w, {}, [('p', P)] * M
    return w, {}, [('p', P + m) for m in range(M)]

