# Per-residual losses and row weights — design

**Status: built.** The engine is `rowsolve/fit.py` (`_Kernels`). The losses
are in `rowsolve/losses.py`. Tests: `tests/test_fit_loss.py` and
`tests/test_losses.py`.

A term's residual program gives M residuals per row. Each residual has a
loss ρ (½r² by default) and a row weight w, and the objective is

    L = Σ_terms Σ_rows Σ_m  w_m · ρ_m(r_m)

The terms come from the row system (docs/ROWSYSTEM.md §2.3):
- **Losses:** gsvk.Programs of kinds ('value', 'row'), `(r, p, k) -> ρ` or
  `(ρ, W)`.
- **Weights:** one of the shapes (1, 1), (n, 1), (1, M) and (n, M). The
  solver binds a (1, ·) weight as constants and an (n, ·) weight as payload
  columns.

## 1. Semantics

- **`loss()`** is Σ w ρ(r) over terms, rows and residuals.
- **`gradient()`** is Jᵀ(w ψ), with ψ = ρ'(r) derived by gsvk's AD (`gsvk.vjp`
  of w ρ at r).
- **`hvp(v)`** is Jᵀ(w W)J v, and **`diagonal()`** is diag(Jᵀ(w W)J). W ≥ 0
  is the loss's Gauss–Newton weight, 1 unless the loss returns `(ρ, W)`.
- **`residuals()`** reads r in natural units. A row with weight 0 still
  reports its misfit.
- **Masking.** A masked row (a NaN position) adds nothing, even where ψ(0) ≠ 0.
- **NaN.** A NaN residual stays NaN in ρ, ψ, the loss and the gradient.

**The model.** Per residual, each Gauss–Newton step minimises

    w ρ(r + Jδ) ≈ w ρ(r) + w ψ·Jδ + ½ w W (Jδ)²

Levenberg–Marquardt's predicted reduction ½(μ xᵀDx − gᵀx) holds for any
such model, with g = Jᵀ(wψ) and H = Jᵀ(wW)J. The gain ratio compares it
with the actual decrease of L.

## 2. The Gauss–Newton weight

ψ is fixed by ρ, but W is a choice. The default is W = 1:

| W | Exact (W = ρ'') for | Upper bound (ρ'' ≤ W) for | Fails on |
|---|---|---|---|
| **1** | ½r² | losses normalised to ½r² at 0: Huber, Cauchy, the wrapped Gaussian | none of these (a loss scaled inside ρ needs its own W, so scale with w instead) |
| ρ''(0) | any scaled quadratic | losses whose curvature peaks at 0 | a branch tie at 0 (`where(r > 0, ½r², 0)` gives 0); needs second derivatives |
| max(ρ'', 0) | piecewise quadratics | none in general | residuals where W = 0 but ψ ≠ 0 (Huber's linear part, Cauchy's tail, a wrapped row near a branch point) |

**An upper bound matters.** If ρ'' ≤ W everywhere and the residual is
linear, the model lies above the loss. A step then lowers the loss by at
least its predicted amount.
- For the wrapped Gaussian this is a soft EM: each step is a least-squares
  solve against a soft-unwrapped target.
- Measured ρ'' of the wrapped Gaussian, m = 1:

| τ | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| max ρ'' (at r = 0) | 1.000000 | 1.000000 | 0.999814 | 0.914750 |
| min ρ'' (at m/2) | −99 | −24 | −5.25 | −4.02 |

W = 1 is an upper bound for every loss normalised to ½r² at 0. It is
never singular, and needs no second derivatives. The weight w multiplies
it, so scaling the loss through w keeps the bound.

## 3. Why the loss is composed with the residual

τ = 0 is a plain residual, `ops.wrap(r, m)`, with loss ½wrap(r)². For τ > 0,
writing the loss as a residual r̃ = sign(wrap(r))·√(2ρ) (so that ½r̃² = ρ)
gets the gradient right but fixes the Gauss–Newton weight at (dr̃/dr)² =
ψ²/2ρ:

| r | 0 | 1e-30 … 0.2 | 0.4 | 0.4999 |
|---|---|---|---|---|
| dr̃/dr (τ = 0.1, m = 1) | **0** | 1 | 0.99989 | 0.0049 |

At r = 0 exactly, sign(0) = 0 and the residual drops out of `hvp` and
`diagonal`, which hits every row whose reading is exactly 0 at c = 0. In
float32, 2ρ also underflows below |r| ≈ 1e-19. So the engine composes
w ρ ∘ r, which lets ψ and W be set separately.

## 4. Row weights multiply the loss

The weight multiplies the loss, w ρ(r). It is not folded into the residual
as √w r (owner, 2026-11-24):
- **What it keeps.**
  - Residuals stay in natural units, and loss parameters (a wrapped
    period, a cut) stay physical.
  - Programs state only the measurement or the physics.
  - A residual program's digest doesn't change when the weights do.
  - w = 0 turns a residual off cleanly, where √0·m would give wrap(r, 0) =
    NaN.
- **How it applies.** The engine applies w in each pass: w ρ in the
  forward's ρ output, w ψ as the backward's seed, w W y in the hvp, and
  √(w W) J in the diagonal. A plain residual is ½ w r², with seed w r and
  W = w, and needs no loss program.
- **Measured** against folding √w into the residual and the period
  (2026-11-24, finest level, the same coefficients):

| | Same objective (relative difference) | A/B per GN step, end to end | A/B per GN step, from kernel times (A/A) |
|---|---|---|---|
| A 2D+t problem (4 terms, 2.3M rows) | loss 2.5e-9, hvp 1.6e-7 | 1.0044 | 1.012 (1.0003) |
| A 4D problem (3 terms, 8.6M rows) | loss 6.0e-9, hvp 1.2e-7 | 0.9986 | 0.998 (0.9997) |

## 5. How it runs

Per term (docs/FIT.md §3), from the residual program and the losses:

| Pass | Plain residual m | With a loss on residual m |
|---|---|---|
| forward | r_m saved; ρ column ½ w r² | r_m saved; ρ column w ρ(r_m) |
| backward (`gradient`) | seed w r_m | seed w ψ(r_m) (vjp of w ρ) |
| tangent (`hvp`, first half) | y = Jv | unchanged |
| hvp (second half) | seed w y_m | seed w W(r_m) y_m |
| jacobian (`diagonal`) | √w J | √(w W(r_m)) J |

- **ψ and W are recomputed** from the saved r in each tape that needs them,
  not saved. The tapes are straight-line, and a pass costs its traffic,
  not its arithmetic.
- **A W that depends on r** reads the saved r. Such a term runs the forward
  first when the primal has moved, in a capture's replay too.
- **ρ is stored for every residual,** so the loss pass reads one block of
  columns. ½r² is 0.5·(r·r): r·r rounds once and the half is exact.
- **A masked lane** never runs the adjoint's tape, so ψ(0) ≠ 0 cannot leak
  (`test_masked_samples`).
- **Limits.** The tape limits (512 instructions, 32 literals, 256 registers)
  include the loss's and the weight's instructions. `RowSystem.check()`
  compiles every pass and reports them.

## 6. Precision: write ρ with ρ(0) = 0

The loss pass sums ρ (float32, rounded once) in double-float. With signed
ρ, the sum's error is relative to Σ|ρ|, not to the loss, so a constant
offset in ρ costs digits near convergence. Take the wrapped Gaussian
written without subtracting its value at 0, where ρ(0) = −σ² log(1 +
2e^{−m²/2σ²}). Measured on 1M rows near convergence (|wrap r| ~ 0.01 m,
m ∈ [0.5, 2]), float32 against float64:

| τ | offset / loss | Error of the sum, ρ(0) ≠ 0 | Error of the sum, ρ(0) = 0 |
|---|---|---|---|
| 0.1 | 0 | 8.6e-10 | 8.3e-10 |
| 0.2 | 6.0e-3 | 2.7e-8 | 7.3e-9 |
| 0.3 | 15 | 8.3e-6 | 2.2e-7 |

## 7. The losses

`rowsolve.losses.wrapped(r, m, tau)` is the wrapped Gaussian of an aliased
reading: r ≡ 0 (mod m) at temperature σ = τm, over the branches −1, 0, 1,
less its value at 0. It is written with the centre branch factored out, so
on [−m/2, m/2] the other branches enter through log1p of exponents ≤ 0. σ
has a floor of 1e-3·m, so τ = 0 is the sawtooth ½wrap(r)² to float32's
precision. Use τ up to about 0.3: above that, three branches stop being
smooth at half a period.

A loss is authored as a Program:

```python
loss = gsvk.Program(lambda r, p, k: rowsolve.losses.wrapped(r, k.m, k.tau), ('value', 'row'))
```

The same function evaluates on numpy arrays. `tests/test_losses.py` checks
it against a float64 oracle of its value and derivative.
