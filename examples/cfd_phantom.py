"""The CFD phantom (vkflow's flow5 recipe, production path) fitted by rowsolve.

The recipe's objective, stated on gsvk's terms instead of as vkjet rows:
- **data:** about 1M unwrapped velocity rows (the cached unwrap of the
  phantom's z velocity at venc 0.308) and 1M wall-image rows on the
  indicator channel, as one term: r = Σ_c d_c f_c − s;
- **physics:** at k = 2 quadrature nodes in every occupied cell of the
  finest grid, one term with five residuals per node: the three
  Navier–Stokes momentum equations (skew-symmetric convection, pressure in
  channel 3, viscosity ν = 1e-3), continuity, and optical flow of the
  indicator (channel 4), in world units scaled by Lh, weighted as the
  recipe's (phys = 0.03 of the velocity rows' count, λ_c = 1, λ_of = 0.05);
- **the field:** 5 channels (u, v, w, θ, I) on (t, x, y, z): t periodic, x,
  y, z clamped cubic B-splines (vkjet: periodic bases with x clamped), base
  grid (6, 6, 6, 10) refined three times to (48, 48, 48, 80) cells;
- **the box:** t is the cycle. The frames are its cell centres (T[0] = dt/2),
  so the period is len(T)·dt, on [T[0] − dt/2, T[-1] + dt/2]; on [T[0],
  T[-1]] (vkjet's) the periodic knot vector puts the last frame on the
  first. x, y, z span the voxels widened by 1e-3 of a finest cell at each
  end: a knot vector reads x == hi on the left end's piece, and lumen voxels
  lie on the z = Z[-1] face;
- **the solve:** Gauss–Newton, 24 CG iterations, BPX over the 4 levels.

Quadrature nodes are a Latin hypercube per cell, not vkjet's pcg32 nodes,
and the boundaries are the knot vector's, so the loss is not vkjet's: the
comparison is the recipe's scores (u/v/w correlation with the CFD truth at
peak diastole and systole, inside the lumen and on its shell) and time.

With --venc v (vkflow's flow5_vkjet_video.py --venc v --tau t): the velocity
rows carry the raw aliased reading s = wrap(V_z, v) and nothing unwraps them
before the solve. They are their own term, with the wrapped-Gaussian loss of
period m = 2v at temperature t (rowsolve.losses.wrapped); the wall-image
rows stay a plain term.

Run: python examples/cfd_phantom.py [--steps 105] [--cg 24] [--device 2]
                                    [--venc 0.308 --tau 0.25]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                  # noqa: E402
import rowsolve                                              # noqa: E402

KV = gsvk.KnotVector
SF = os.path.expanduser('~/projects/splineflow/data')
BASE = os.path.expanduser('~/Baseline/cfd_data')
UNWRAP = os.path.expanduser('~/data/cfd_phantom/unwrapped_grid_venc0.308.npy')
PHYS, NU, LOF, LAM_C = 0.03, 1e-3, 0.05, 1.0


def nearest(A, q):
    i = np.searchsorted(A, q).clip(1, len(A) - 1)
    return i - (np.abs(q - A[i - 1]) <= np.abs(q - A[i]))


def shell_band(mask, sp, width):
    """|signed distance| <= width: a voxel whose nearest voxel of the other
    class lies within width (Euclidean, between centres, voxel spacing sp),
    per frame as the recipe's distance_transform_edt, without scipy."""
    r = int(math.ceil(width / min(sp)))
    offs = [(a, b, c) for a in range(-r, r + 1) for b in range(-r, r + 1)
            for c in range(-r, r + 1)
            if (a, b, c) != (0, 0, 0)
            and np.float32(math.sqrt((a * sp[0]) ** 2 + (b * sp[1]) ** 2 + (c * sp[2]) ** 2))
            <= width]

    def shifted(m, o, fill):
        out = np.full_like(m, fill)
        src = tuple(slice(max(0, -k), m.shape[i + 1] - max(0, k)) for i, k in enumerate(o))
        dst = tuple(slice(max(0, k), m.shape[i + 1] - max(0, -k)) for i, k in enumerate(o))
        out[(slice(None),) + dst] = m[(slice(None),) + src]
        return out

    near_out = np.zeros_like(mask)        # an inside voxel with an outside one near
    near_in = np.zeros_like(mask)
    for o in offs:
        near_out |= ~shifted(mask, o, True)
        near_in |= shifted(mask, o, False)
    return (mask & near_out) | (~mask & near_in)


def build(a):
    t0 = time.time()
    ax = np.load(os.path.join(BASE, 'axes.npz'))
    T, X, Y, Z = (np.asarray(ax[k], np.float64) for k in 'TXYZ')
    base = tuple(int(v) for v in a.base_grid.split(','))
    finest = tuple(b << (a.levels - 1) for b in base)
    dt = float(T[1] - T[0])
    lo = np.array([T[0] - dt / 2, X[0], Y[0], Z[0]])           # the box: see the docstring
    hi = np.array([T[-1] + dt / 2, X[-1], Y[-1], Z[-1]])
    Lh = float(max(hi[1:] - lo[1:]))
    pad = 1e-3 * (hi - lo) / finest
    lo[1:], hi[1:] = lo[1:] - pad[1:], hi[1:] + pad[1:]
    sp = (float(X[1] - X[0]), float(Y[1] - Y[0]), float(Z[1] - Z[0]))
    h = float(np.mean(sp))
    # data: the recipe's subsample of the unified rows
    V = np.load(os.path.join(BASE, 'V.npy'))
    u = np.load(os.path.join(SF, 'cfd_z_synth_unified.npy'), mmap_mode='r')
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(u), a.data, replace=False))
    u = u[pick]
    x, d = np.asarray(u['x'], np.float64), np.asarray(u['d'], np.float64)
    mask = (np.abs(V) > 1e-4).any(axis=-1)
    ni = (nearest(T, x[:, 0]), nearest(X, x[:, 1]), nearest(Y, x[:, 2]), nearest(Z, x[:, 3]))
    if a.venc > 0:                          # the raw aliased reading; nothing unwraps it
        vz = V[..., 2].astype(np.float64)[ni]
        s = ((vz + a.venc) % (2 * a.venc)) - a.venc
        print(f'[wrap]      venc {a.venc:g}, m {2 * a.venc:g}, tau {a.tau:g}; '
              f'{100 * float((np.abs(vz) > a.venc).mean()):.2f}% of rows aliased', flush=True)
    else:
        s = np.load(UNWRAP, mmap_mode='r')[ni].astype(np.float64)
    # wall image: the shell of the segmentation, |sdf| <= 2h
    ind = shell_band(mask, sp, 2 * h).astype(np.float64)
    rng = np.random.default_rng(0)
    idx = rng.choice(mask.size, 1_000_000, replace=False)
    it, ix, iy, iz = np.unravel_index(idx, mask.shape)
    x_seg = np.stack([T[it], X[ix], Y[iy], Z[iz]], 1)
    d_seg = np.zeros((len(x_seg), 5))
    d_seg[:, 4] = 1.0
    xd = np.concatenate([x, x_seg])
    dd = np.concatenate([np.pad(d, ((0, 0), (0, 5 - d.shape[1]))), d_seg])
    sd = np.concatenate([s, ind[it, ix, iy, iz]])
    n_vel = int((np.linalg.norm(dd[:, :3], axis=1) > 1e-6).sum())

    kvs = [KV(np.linspace(lo[0], hi[0], base[0] + 1))]                 # t: periodic
    kvs += [KV(np.linspace(lo[i], hi[i], base[i] + 1)).left_pad(3).right_pad(3)
            for i in (1, 2, 3)]                                       # x, y, z: clamped
    field = rowsolve.Field(kvs, order=4, levels=a.levels, n_ch=5)

    # collocation: every occupied finest cell, k quadrature nodes each
    mi = np.nonzero(mask)
    node = np.stack([T[mi[0]], X[mi[1]], Y[mi[2]], Z[mi[3]]], 1)
    cell = np.clip(np.floor((node - lo) / (hi - lo) * finest).astype(np.int64), 0,
                   np.array(finest) - 1)
    cells = np.unique(cell, axis=0)
    q = rowsolve.cell_samples(field, k=a.k, seed=0, cells=cells)
    lam = PHYS * n_vel / len(cells)

    row = lambda E, p, k: [sum(p[c] * E[0][c] for c in range(5)) - p[5]]
    pay = np.concatenate([dd, sd[:, None]], 1)
    if a.venc > 0:                          # wrapped velocity rows, plain wall-image rows
        vel = np.linalg.norm(dd[:, :3], axis=1) > 1e-6
        m = 2 * a.venc
        data = [rowsolve.Term(row, xd[vel], payload=pay[vel], consts={'tau': a.tau},
                              loss=lambda r, p, k: rowsolve.losses.wrapped(r, m, k.tau),
                              name='velocity (wrapped)'),
                rowsolve.Term(row, xd[~vel], payload=pay[~vel], name='wall image')]
    else:
        data = [rowsolve.Term(row, xd, payload=pay, name='data')]

    def physics(E, p, k):
        val, dt = E[0], E[1]
        grad = (E[2], E[3], E[4])                                  # ∂/∂x, ∂/∂y, ∂/∂z
        lap = (E[5], E[6], E[7])
        div = grad[0][0] + grad[1][1] + grad[2][2]
        mom = []
        for i in range(3):
            conv = sum(val[j] * grad[j][i] for j in range(3))
            mom.append(k.wm * (Lh * (dt[i] + grad[i][3]) - NU * Lh * Lh * sum(L[i] for L in lap)
                               + Lh * conv + 0.5 * Lh * val[i] * div))
        of = Lh * (dt[4] + sum(val[j] * grad[j][4] for j in range(3)))
        return mom + [k.wc * Lh * div, k.wo * of]

    phys = rowsolve.Term(physics, q, jet=[(), (0,), (1,), (2,), (3,), (1, 1), (2, 2), (3, 3)],
                         consts={'wm': math.sqrt(lam / a.k), 'wc': math.sqrt(lam * LAM_C / a.k),
                                 'wo': math.sqrt(lam * LOF / a.k)}, name='physics')
    print(f'[problem]   {len(x):,} velocity + {len(x_seg):,} wall-image rows; '
          f'{len(cells):,} occupied cells x k={a.k} = {len(q):,} physics nodes x 5; '
          f'field {field.shape}  ({time.time() - t0:.0f}s)', flush=True)
    return field, data + [phys], dict(T=T, X=X, Y=Y, Z=Z, V=V, mask=mask)


def scores(res, g, venc=0.0):
    T, X, Y, Z, V, mask = g['T'], g['X'], g['Y'], g['Z'], g['V'], g['mask']
    er = mask.copy()
    for _ in range(3):
        nxt = er.copy()
        for k in (1, 2, 3):
            nxt &= np.roll(er, 1, k) & np.roll(er, -1, k)
        er = nxt
    shell = mask & ~er
    Xg, Yg, Zg = np.meshgrid(X, Y, Z, indexing='ij')
    qp = np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], 1)
    out = {}
    for tk, lab in ((29, 'peak diastole'), (6, 'peak systole')):
        q = np.concatenate([np.full((len(qp), 1), T[tk]), qp], 1)
        U = res(q)
        Vf = V[tk].reshape(-1, 3).astype(np.float64)
        m, sh = mask[tk].reshape(-1), shell[tk].reshape(-1)
        cc = [float(np.corrcoef(U[m, k], Vf[m, k])[0, 1]) for k in range(3)]
        cs = [float(np.corrcoef(U[sh, k], Vf[sh, k])[0, 1]) for k in range(3)]
        out[tk] = (cc, cs)
        print(f'[score]     t{tk} {lab:<14} u/v/w {cc[0]:.3f}/{cc[1]:.3f}/{cc[2]:.3f}'
              f'   shell {cs[0]:.3f}/{cs[1]:.3f}/{cs[2]:.3f}'
              f'   max|w| {np.abs(U[m, 2]).max():.3f} (GT {np.abs(Vf[m, 2]).max():.3f})',
              flush=True)
    if venc > 0:
        # vkflow's branch index: a constant offset of a whole wrap over a
        # region barely moves a correlation; the branch answers whether the
        # unwrapping worked. Per frame, the lumen voxels whose fitted w lies
        # on the truth's wrap branch.
        m, ok, tot = 2 * venc, 0, 0
        for tk in range(len(T)):
            msk = mask[tk].reshape(-1)
            q = np.concatenate([np.full((int(msk.sum()), 1), T[tk]), qp[msk]], 1)
            wf = res(q)[:, 2]
            vt = V[tk].reshape(-1, 3)[msk, 2].astype(np.float64)
            sg = ((vt + venc) % m) - venc
            ok += int((np.round((wf - sg) / m) == np.round((vt - sg) / m)).sum())
            tot += len(vt)
        out['branch'] = ok / max(tot, 1)
        print(f'[branch]    {100 * ok / max(tot, 1):.3f}% of {tot:,} lumen samples on the correct '
              'wrap branch', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-grid', default='6,6,6,10')
    ap.add_argument('--levels', type=int, default=4)
    ap.add_argument('--steps', type=int, default=105)
    ap.add_argument('--cg', type=int, default=24)
    ap.add_argument('-k', type=int, default=2)
    ap.add_argument('--data', type=int, default=1_000_000)
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--save', default=None, help='write the coefficients (.npy)')
    ap.add_argument('--venc', type=float, default=0.0,
                    help='> 0: raw aliased velocity rows, wrap(V_z, venc), with the wrapped '
                         'loss (m = 2 venc); 0: the production path (unwrapped rows)')
    ap.add_argument('--tau', type=float, default=0.25,
                    help='the wrapped rows\' branch temperature, sigma = tau m')
    a = ap.parse_args()
    dev = gsvk.device(a.device)
    t0 = time.time()
    field, terms, g = build(a)
    last = [time.time()]

    def progress(info):
        now = time.time()
        if info['step'] % 5 == 0 or not info['accepted']:
            print(f"[step]      {info['step']:4d}  loss {info['loss']:.6g}  "
                  f"{'ok ' if info['accepted'] else 'rej'}  mu {info['mu']:.2e}  "
                  f"rho {info['rho']:.3f}  ({now - last[0]:.1f}s)", flush=True)
        last[0] = now

    t1 = time.time()
    res = rowsolve.solve(field, terms, rowsolve.GaussNewton(steps=a.steps, cg_iters=a.cg,
                                                            precond=rowsolve.BPX()),
                         device=dev, callback=progress)
    d = res.diagnostics
    print(f'[fit]       loss {res.loss:.6g}  steps {d["steps"]} ({d["accepted"]} accepted)  '
          f'solve {time.time() - t1:.0f}s  total {time.time() - t0:.0f}s', flush=True)
    if a.save:
        np.save(a.save, res.coef.numpy())
    scores(res, g, a.venc)


if __name__ == '__main__':
    main()
