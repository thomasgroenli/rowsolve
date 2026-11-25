# rowsolve.fit — the passes

The solver's engine: least squares of one coefficient tensor against terms
with programmable residuals. The passes are gsvk calls: programs derived
with `gsvk.Derivatives` and `gsvk.vjp`, run by `gsvk.Gather` and
`gsvk.Scatter`, the loss a `gsvk.Map` sum. The kernels, the program
language and the differentiation are gsvk's (gsvk docs/GATHER.md). The
solver (docs/ROWSYSTEM.md §3) binds each row-system term to each stage's
space as a `rowsolve.fit.Term` and runs these passes; it is internal, not
the contract.

## 1. Usage

```python
import gsvk
import rowsolve
from rowsolve.fit import Term

B, Bxx, Byy = ...                         # gsvk.Basis1D: value and second-derivative pieces,
                                          # same table / stride / coef_period / order per dim
data = Term([[B, B]], lambda E, p, k: [E[0][0] - p[0]],
            x_data, payload=y)                               # y: (n, 1) targets
pde = Term([[Bxx, B], [B, Byy]],                             # tpb 0 = d2/dx2, tpb 1 = d2/dy2
           lambda E, p, k: [E[0][0] + E[1][0] - p[0]],
           x_col, payload=f, consts={'w': 0.1}, weights=[('k', 'w')])   # w ρ(r)

fit = rowsolve.fit.Fit(primal, [data, pde])
print(fit.loss())                         # sum of every residual's loss: 1/2 r^2 here (GPU)

fit.gradient(g)                           # g += d loss / d primal, for your own optimiser
fit.hvp(v, Hv)                            # Hv += J^T W J v at that gradient's primal (CG)
fit.diagonal(d)                           # d += diag(J^T W J) there (Marquardt, Jacobi)
fit.set_consts(1, w=0.5)                  # constants change without recompiling
```

- **`Term(tpbs, program, x, payload=None, consts=None, loss=None, weights=None, kernels=None)`**
  - `tpbs`: a list of tpbs, each a list of `Basis1D` per primal dim.
  - `x`: `(n, ndim)` `gsvk.ENCODED` positions.
  - `payload`: `(n, P)` float32, rows in `x`'s order.
  - `consts`: `{name: value}`.
  - `loss`: each residual's loss ρ(r), by default ½r² (docs/LOSS.md). A
    callable `loss(r, p, k) -> rho` or `-> (rho, W)` for every residual, or
    a list with one per residual (`None` for ½r²), written in the program
    language. The gradient is Jᵀψ with ψ = ρ'(r), which the tracer derives.
    `hvp` and `diagonal` use JᵀWJ, W the loss's Gauss–Newton
    weight, by default 1.
  - `weights`: each residual's row weight w, multiplying its loss and its
    Gauss–Newton weight (docs/LOSS.md §4): `('k', name)` a constant,
    `('p', column)` a payload column, `None` for 1.
  - `kernels`: the term's `_Kernels`, built once (device-free) and shared by
    every space the term is bound to; `kernels(row_system_term, n_ch)`
    builds them.
- **`Fit(primal, terms)`** traces every program and builds the gather and
  scatter programs. Each pass is gsvk calls (§3); they return once queued.
  Data errors (shapes, addressing) surface at the first pass, where gsvk
  checks the call.
- **`residuals()`** returns each term's `(n, n_residuals)` array.
  - A masked sample (a NaN fraction in x) reads as NaN. It adds nothing to
    the loss, the gradient or the products.
  - Inside, the forward gather writes zeros for it, so the loss leaves it
    out without reading x; `residuals()` sets the NaN rows from x on the host.
  - A NaN residual at an unmasked sample (a NaN observation in the payload,
    or the program outside its domain) is not a mask. It stays NaN in the
    loss and in the gradient at the coefficients the sample addresses.
    Masking only comes from x, so the fit cannot drop a sample by driving
    its residual to NaN. Mask a missing observation by giving its x a NaN
    fraction.
- **`loss(out=None)`** is Σ ρ(r) over every term, sample and residual at
  the current primal (½ Σ r² without losses), reduced on the GPU (§4).
  - The forwards run only if their inputs (primal, positions, bases,
    payload, constants) changed since the last forward. After `gradient`,
    `loss` only reduces.
  - Returns a float, reading back two floats. With `out`, a `(2,)` float32
    tensor, it writes (hi, lo), the loss being hi + lo, and returns without
    waiting.
- **`gradient(out, accumulate=True)`**: `out (+)= ∂loss/∂primal`.
- **`hvp(v, out, accumulate=True)`**: `out (+)= JᵀWJ v`, the loss's
  Gauss–Newton matrix times v, with J (every residual's Jacobian in the
  primal) and W (each residual's loss weight, 1 for ½r²) at the primal of
  the last forward pass: `residuals`, `loss` or `gradient`. If the primal,
  a term's `x` or a basis has changed since, the call runs the forwards
  first. See §3.
- **`diagonal(out, accumulate=True)`**: `out (+)= diag(JᵀWJ)`, per
  coefficient Σ over samples and residuals of W (∂r/∂c_i)², at the same J as
  `hvp` (and with the same rule for running the forwards). This is the
  diagonal Marquardt damping and a Jacobi preconditioner need.
- **`tests/oracle.py`** `fit_term` is the float64 oracle of one term.

Sorted positions (by cell, `gsvk.sort_plan`) matter as much as for
any scatter: the adjoint pass uses the grouped scatter for sorted samples. With
a plan, pass `plan.x_sorted` as `x` and the payload in the same order:
`gsvk.permute(payload, payload_sorted, plan.sample_indices)`.

## 2. Programs

The program language and its limits are gsvk's (gsvk docs/GATHER.md §2,
§5): `E[j][c]`, `p[i]` (the payload's columns), `k.name` (the term's
constants), the operators and `gsvk.ops`. A term's losses (docs/LOSS.md)
are functions `loss(r, p, k)` in the same language.

## 3. How a term runs

Per term, from the residual program `fn(E, p, k)`:
- **`D = gsvk.Derivatives(fn)`**: the jet, and `D.saved`, the jet entries
  the derivatives read (none for a linear program).
- **The forward** (a `gsvk.Gather`): the residuals r and the `D.saved`
  values into the saved state `S` (one row per sample), and each residual's
  ρ into a second output (½r² for a plain residual, the loss's ρ
  otherwise; every term writes it, for the loss's sum).
- **`gradient`** (a `gsvk.Scatter`): `D.vjp(saved, ψ)` with ψ_m = ρ'_m(r_m)
  by `gsvk.vjp` of the loss at the saved r (r itself for ½r²), through the
  default tap.
- **`hvp`**: a tangent `gsvk.Gather` over v, `y = D.jvp(saved, Ev)`, then a
  `gsvk.Scatter` of `D.vjp(saved, W·y)`, W the loss's weight at the saved r.
- **`diagonal`**: a `gsvk.Scatter` of √W·J (`D.jacobian`), grouped by
  (residual, channel), through a tap that adds each group's (Σ J·w)²: not
  linear in w, so taps that share a coefficient merge (gsvk GATHER §4).
- **`loss`**: per term a `gsvk.Map` sum of ρ into a (hi, lo) pair, then a
  sum over the pairs (§4).

The forwards run before any scatter of a call. `hvp` and `diagonal` take J
at the last forward's primal and run the forwards first only if a term
reads its saved state (`D.saved` not empty, or a W that depends on r) and
an input moved since (the primal, positions, bases, payload or constants).
Inside a gsvk capture the same holds at replay: the fit registers
`before_replay` (relinearise if the first captured call took the saved
state as current) and `after_replay` (its linearisation follows the
block's forwards).

## 4. The loss

Each term's ρ output is summed by a `gsvk.Map` with `sum=('hi', 'lo')`: a
double-float sum (TwoSum pairs, about float64's accuracy over the float32
values) in an order fixed by the element count, written as the (hi, lo)
pair; the pairs are then summed the same way. The same residuals give the
same bits. ρ = ½r² rounds once (the half is exact), so a plain term's loss
is within about one float32 rounding of the exact sum of its residuals'
squares; with losses the bound is relative to Σ|ρ| (write ρ with ρ(0) = 0,
docs/LOSS.md §6).

## 5. Design decisions and the experiments behind them

Measured on an RTX 3090, 1e6 sorted samples. The details and the prototypes
are in gsvk docs/TUNING.md §9.

- **One walk per term and pass, not one per tpb.** Coefficient loads and
  scatters dominate a walk, and weight arithmetic is cheap. An N-tpb
  gradient therefore costs 0.32–0.33× N separate forward and adjoint
  applies at N = 4, and 0.23–0.25× for 3D Navier–Stokes (7 tpbs, 24 jet
  entries).
- **A fresh residual, two walks per step.**
  - **The delayed residual** scatters the residual saved on the previous
    visit, in the same walk that gathers the next one. It reaches the same
    least-squares answer, but costs as much as a forward plus an adjoint, and
    its delay limits ω to about 1.3, against 2.
  - **Fusing both walks into one dispatch** cost 1.3–1.5×, because the
    adjoint's loop layout gathers at half the forward's speed.
- **No per-coefficient local update.** `c_i += η·w_i·(y − c_i)` is exact
  gradient descent on Σ w_i (y − c_i)², a Jensen upper bound of the data
  fit. It converges to a local average of the data, which is only h²
  accurate. A fit needs the whole row's residual.
- **`hvp` costs about a `gradient`** (0.95–1.10× on the §9.1 terms): two
  walks, one over v and one scatter, with the primal's jet in the saved
  state. Gathering the primal's jet again inside every product would add a
  third walk.
- **`diagonal` costs one adjoint pass** at a linearised primal: 0.46–0.55×
  a `gradient` for the data and linear terms, 0.65–0.72× for Navier–Stokes.
  A row-sum bound such as `scaling` is cheaper to build into a step but is
  not the diagonal: Marquardt damping must inflate each coordinate by the
  same relative amount, which needs the diagonal itself.
- **The loss is reduced on the GPU.** Reading every residual back and
  summing on the host cost 13.7 ms (data fit) and 28.5 ms (3D
  Navier–Stokes) at 1e6 samples. `loss()` costs 0.14 / 0.61 ms with the
  forwards, and 0.07 / 0.10 ms when the residuals are current. The
  reduction alone is 0.03–0.08 ms. A plain float32 tree loses a small sum
  next to a large one, which test_loss_reduction checks: one r² of 2³⁰
  among 300k ones.
- **Minimal saved state (option B),** so the backward runs in the adjoint.
  It saves 5–15% of a step's traffic over saving G. For linear programs only
  the residuals are saved.
- **Programs are compiled in, not interpreted.** A tape read from a buffer at
  runtime spilled every register to local memory. A tape in specialisation
  constants walked by an unrolled loop compiled to the same code as
  hand-written GLSL, but only while the driver unrolled the loop. With the
  full instruction set it stopped doing so, and a program using `sin` ran
  4x slower interpreted. gsvk now writes each program into the module as
  straight-line SPIR-V (§3, gsvk TUNING §9.2).
- **The adjoint's per-tap step is tape, not kernel modes.** The gradient,
  scaling and diagonal were three hard-coded combine steps. As per-tap
  phases they compile to the same code (gsvk TUNING §9.2), and the kernel knows
  nothing about derivatives: new products are tracer work. Only an
  operation that is nonlinear in the tap weights and doesn't fit the
  per-tap phase would need the kernel to change.
- **Terms per set of positions.** Data and collocation points get their own
  tpbs and programs, so no sample pays for operators it does not use.

## 6. Files

| File | What |
|---|---|
| `rowsolve/fit.py` | `Term`, `_Kernels`, `Fit`: the term's programs, tensors, linearisation, capture hooks |
| `tests/oracle.py` | the float64 oracle of one term |
| `tests/test_fit.py`, `tests/test_fit_loss.py`, `tests/test_fit_capture.py` | the passes, losses, weights and capture semantics |
