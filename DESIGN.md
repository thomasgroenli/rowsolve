# rowsolve — design

**Status: being built** (decisions ruled 2026-10-09, §9): steps 1–5 of §8
are in. On the CFD phantom rowsolve matched or beat vkjet's scores on every
component in 593 s against vkjet's ~649 s (README). Of §7's gaps, wrapped
rows at τ > 0 are in (gsvk's per-residual loss, `rowsolve.losses`): with raw
aliased readings rowsolve puts 96.93% of the lumen on the correct wrap
branch, vkjet 96.72%. **In vivo parity reached** (owner, 2026-10-19): on
the accepted JA9EJG9O recipe, the same rows as vkjet's (cardiacrows
`scripts/fit_rowsolve.py`, `notebooks/fit_invivo_rowsolve.ipynb`), 35
steps in 8.0 s against vkjet's 37.4 s. Next: cardiacrows moves to
rowsolve's API; the other gaps.

rowsolve fits a field, a tensor-product spline with channels, to residuals
stated as gsvk programs: Gauss–Newton with Levenberg–Marquardt damping, a
preconditioned CG solve per step, and a BPX multilevel preconditioner. It
is a client of gsvk (the layering of 2026-10-06: volkano → gsvk → rowsolve
→ cardiacrows):
- **No Vulkan, no kernels, no basis math** in rowsolve. Everything that
  touches the GPU is a gsvk primitive.
- **The API is gsvk's own terms** (ruled 2026-10-09): spaces from knot
  vectors, residuals as traced programs over a jet. There is no row table;
  vkjet's `OperatorTable` rows become programs.
- **Boundaries are the knot vector's** (ruled 2026-10-09): clamped axes are
  padded B-splines, saturation is ghost knots. vkjet puts periodic bases on
  every axis and clamps x on the host, so its edge coefficients wrap round
  to the other edge; fits differ from vkjet near domain edges, and parity is
  judged on scores.
- vkjet keeps serving cardiacrows and vkflow until rowsolve matches it on
  the CFD phantom and an in vivo case; cardiacrows then moves to rowsolve's
  API. Both are matched (in vivo: owner, 2026-10-19).

## 1. What gsvk provides

| rowsolve needs | gsvk primitive |
|---|---|
| Spaces per level, nested | `gsvk.bspline` on `KnotVector.refine` chains; `gsvk.Space` |
| Derivatives on the same positions | `Space.dx` (same knots, table, stride) |
| Residuals, gradient, JᵀJv, diag(JᵀJ), loss | `gsvk.Gather`, `gsvk.Scatter`, `gsvk.Map` with `gsvk.Derivatives` / `gsvk.vjp`, composed in `rowsolve.Fit` (docs/FIT.md; moved from gsvk with gsvk's core split) |
| CG vector updates, dots, max | `gsvk.Map` (scalars in a device tensor; fused sum / max) |
| One CG solve as one submission | `dev.capture()`, `replay()` |
| BPX restriction and prolongation | `gsvk.prolongation` / `projection` → `Kron.T`, `Kron` |
| Evaluating the result | `x @ (A @ c)`, `M.dx` |

**Not in gsvk yet** (§7): per-sample leverage for ALM multiplier splitting,
and a sample subset per call (minibatching). The per-residual loss is in.
Quadrature nodes stay explicit samples (§7).

## 2. Stating a problem

```python
import gsvk, rowsolve
from gsvk import ops
KV = gsvk.KnotVector

field = rowsolve.Field(                          # the unknown: B-splines per level
    kvs=[KV(t), KV(x).left_pad(3).right_pad(3), KV(y).left_pad(3).right_pad(3),
         KV(z).left_pad(3).right_pad(3)],         # the coarsest level's knots
    order=4, levels=4, n_ch=4)                    # finest = kv.refine(levels - 1)

doppler = rowsolve.Term(
    jet=[()],                                     # E[0][c]: the value of channel c
    program=lambda E, p, k: [k.w * (E[0][1] * p[0] + E[0][2] * p[1] + E[0][3] * p[2] - p[3])],
    x=positions, payload=beams_and_velocity, consts={'w': 1.0})

continuity = rowsolve.Term(
    jet=[(1,), (2,), (3,)],                        # ∂/∂x, ∂/∂y, ∂/∂z
    program=lambda E, p, k: [k.w * (E[0][1] + E[1][2] + E[2][3])],
    x=rowsolve.cell_samples(field, k=2, seed=0), consts={'w': 0.1})

result = rowsolve.solve(field, [doppler, continuity],
                        rowsolve.GaussNewton(steps=100, cg_iters=24, precond=rowsolve.BPX()))
u = result(x_eval)                               # (n, n_ch): x @ (A @ c)
result.coef, result.losses, result.diagnostics
```

- **`Field`** is the unknown: one space per level, nested, and the
  coefficient tensor `(*A.shape, n_ch)` of the finest. From coarse knot
  vectors it builds B-splines on `kv.refine(l)`; a hand-made hierarchy
  (`Field(spaces=[A_0, …, A_L])`) also works if each level lies in the
  next, or a non-nested finest space (§4.2).
- **`Term`** is a residual block, a specification not yet bound to a
  space:
  - `jet`: the derivatives the program reads, each a tuple of axes (`()` the
    value, `(1,)` ∂/∂x₁, `(1, 1)` ∂²/∂x₁², `(0, 2)` a mixed derivative).
    The program sees `E[j][c]`, derivative `j` of channel `c`, as in gsvk.
  - `program`, `payload`, `consts`: as `rowsolve.fit.Term`. A term is weighted by
    scaling its residuals (`k.w`), so a weight changes without a recompile.
  - `loss`: each residual's loss ρ(r, p, k), as `rowsolve.fit.Term`'s
    (docs/LOSS.md); by default ½r². `rowsolve.losses` has vkjet's wrapped
    Gaussian (`wrapped(r, m, tau)`) and the cosine (`cosine(r, m)`), each
    normalised to ½r² at 0 with ρ'' ≤ 1, so the Fit's default Gauss–Newton
    weight 1 bounds its curvature. The solve needs nothing else: `loss`,
    `gradient` and `hvp` follow the loss, and LM's predicted reduction
    holds for any quadratic model.
  - `x`: world positions `(n, ndim)`. rowsolve encodes them for each level
    and sorts each term's samples by cell once (the adjoint's grouped
    scatter needs that order).
- **`cell_samples(field, k, seed)`**: `k` positions in each cell of the
  finest level, the quadrature of a collocation term (vkjet's `k` rows). A
  term over them weights its residuals by `1/√k`.

## 3. The solve

**Gauss–Newton with Levenberg–Marquardt damping**, vkjet's settled rules:
- the step solves `(H + μ·diag(H)) δ = −g` by preconditioned CG, with
  `H = JᵀJ` applied as `Fit.hvp` and `diag(H)` from `Fit.diagonal`;
- μ is a relative inflation in `[1e-6, 1e3]`, starting at `1e-2`;
- the gain ratio `ρ = (L(c) − L(c + δ)) / pred`, with `pred = ½(μ δᵀDδ −
  gᵀδ)`; on acceptance `μ ← μ·max(1/3, 1 − (2ρ − 1)³)`, on rejection
  `μ ← μ·ν`, `ν ← 2ν`;
- the loss is the only metric: `Fit.loss`, summed in double-float.

**One CG solve is one capture**, replayed every step:
- all vector updates are `Map` programs with α, β and the dots in a device
  scalar tensor, so no CG iteration reads the host;
- the host reads only once per step: the trial loss and the predicted
  decrease, for the accept decision.

**Stopping:** a step budget; `stop_rel`, the mean predicted relative
decrease over a window against the floor measured on the run (two gradient
evaluations at the same point); and a cap on rejections.

## 4. Preconditioners

### 4.1 Jacobi and BPX

- **Jacobi:** `z = r / (d(1 + μ) + floor·max d)`, `d = diag(H)` at the
  linearisation, `floor = 1e-2` (BPX's finest level alone). Unfloored, it
  failed in vivo (2026-10-20): coefficients reached only by basis tails have
  d down to 1e-41 of max d, r/d steps them by ~1e16, the Marquardt damping
  shrinks with d and cannot bound that, and optical flow's v·∇I, whose
  Jacobian is 0 at c = 0, blew the trial loss to 1e26: every step rejected.
  Measured in vivo at F = 1e-2·max d from c = 0: 16180 after 35 steps / CG 12
  (BPX 16764); 1e-3 gave 16382, 1e-1 21338; vkjet's `r/(d + μ)` 21062.
- **BPX** (vkjet's formula):

      z = r / (d_L + f_L) + Σ_{l<L} P_l [ (P_lᵀ r) / (d_l + f_l) ],   f_l = floor·max d_l

  - `P_l = gsvk.prolongation(A_l, A_L)`, a `Kron`: each level straight to the
    finest, restriction by `P_l.T` (gathers).
  - `d_l` is the diagonal of the same terms bound to level `l`'s space, at
    coefficients 0 (`Fit.diagonal` on a per-level `Fit`), computed once per
    solve. Recomputing it at the current coefficients was measured neutral
    in vkjet (DESIGN.md: ±0.001 for +21–35% time).
  - `floor = 1e-2` relative to each level's own maximum (vkjet's plateau
    over 1e-2 to 3e-2).
  - About 3.6 ms per apply at 48³×80 with 3 channels (gsvk TRANSFERS.md §4),
    at most about 2% of a CG iteration there.

### 4.2 A non-nested finest space

When the finest space is not a refinement of B-splines (an I-spline, say),
the levels are B-splines on the same knots and the top transfer composes an
L2 projection, pruned to its band:

    P_l = projection(B_L, I_L).prune(0.02) @ prolongation(B_l, B_L)

In gsvk's 2D model of vkjet's fits, this needed the same PCG iterations as a
nested B-spline problem (gsvk TRANSFERS.md §3.3).

## 5. The result

`result.coef` (the finest coefficients), `result.field`, `result(x)` and
`result.dx(d)(x)` (through `x @ (A @ c)`), `result.losses` per step, and
`result.diagnostics`: steps, accepted, μ, ρ, CG iterations, the stopping
reason and floor, and times.

## 6. Reporting

A reporter of tagged lines and one progress line rewritten in place, as
vkjet's `report.py`; a callback per step for the caller's own diagnostics.

## 7. What waits for gsvk

Each gap is a gsvk primitive to design first; rowsolve keeps the policy.

| vkjet feature | Needs in gsvk | Used by |
|---|---|---|
| Wrapped rows at τ > 0 (soft-wrapped loss, GN weight unchanged) | **done**: `Term(loss=...)`, `rowsolve.losses.wrapped` | in vivo Doppler: production τ = 0.10 |
| Wrapped rows at τ = 0 | nothing: `ops.wrap(r, m)` | the CFD phantom |
| ALM multiplier splitting | per-sample ‖J_i‖² and residuals on the GPU | optional (`multipliers`) |
| Minibatching | a sample subset per call (a range after a permute) | optional |

**Quadrature is explicit** (owner, 2026-10-19). A term's quadrature nodes are its samples,
made by `cell_samples`. gsvk does no node expansion in a kernel: that would clutter its
contract as a pure tpb compute library. The case for expansion had been construction
time, and the build never spent its time on nodes. Measured 2026-10-19:
- in vivo: 400k nodes in 0.07 s, bound in 0.1 s;
- the CFD phantom: 6.5M nodes in 2.8 s, bound in 1.0 s per level, about 1% of its 593 s
  solve.

## 8. Build order

1. **The package:** `pyproject.toml` (numpy, gsvk from `~/gsvk`), the test
   runner, a README.
2. **`Field` and `Term`:** levels, binding a term to a level's space (jet →
   tpbs, encoding, sorting), `cell_samples`.
3. **The solve with Jacobi:** GN–LM, PCG in Map programs, capture, the
   stopping rules, `Result`; tested against a dense numpy Gauss–Newton on
   small problems.
4. **BPX:** level diagonals, transfers, the non-nested composition; tested
   on CG iterations against Jacobi.
5. **The CFD phantom** in rowsolve's terms, against vkjet's scores and time.
6. Then §7's gaps, each as a gsvk design first.

## 9. Decisions

Ruled 2026-10-09: the recommendations.
1. **Derivatives** are tuples of axes; the program indexes `E[j][c]`.
2. **Weights** live in the program (`k.w`).
3. **The hierarchy** is coarse knots plus `levels`; `Field(spaces=…)` takes
   a list too.
4. **Quadrature nodes** are a Latin hypercube per cell.
5. **The first parity target** is the CFD phantom at τ = 0.
