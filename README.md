# rowsolve

rowsolve finds the solution of a row system on its space. A **row system**
states one objective completely, as plain arrays:
- the space the solution must lie in: a gsvk.Space, every axis's `Space1D`
  in full;
- the terms: positions, a residual program, losses, constants and row
  weights.

How the solution is reached is rowsolve's business. v1 solves coarse to
fine over a ladder of spaces it derives by knot removal, each stage
Gauss–Newton with Levenberg–Marquardt damping and a Jacobi-preconditioned
CG solve. rowsolve is a client of gsvk: every pass is a gsvk kernel, and it
holds no Vulkan, kernel or basis code. docs/ROWSYSTEM.md is the design.

```python
import gsvk
import rowsolve
from gsvk import ops

KV = gsvk.KnotVector
space = gsvk.Space([gsvk.bspline(KV(tx).left_pad(3).right_pad(3), 4),
                    gsvk.bspline(KV(ty).left_pad(3).right_pad(3), 4)])

data = rowsolve.Term(
    'data', x, gsvk.Program(lambda E, p, k: [E[0][0] - p[0]], ('basis', 'row')),
    payload=y, consts={'m': 2.0, 'tau': 0.1},
    loss=gsvk.Program(lambda r, p, k: rowsolve.losses.wrapped(r, k.m, k.tau), ('value', 'row')),
    weight=q[:, None])                                      # one weight per row
smooth = rowsolve.Term(
    'curvature', nodes, gsvk.Program(lambda E, p, k: [E[0][0], E[1][0]], ('basis', 'row')),
    slots=[(0, 0), (1, 1)], weight=[[1e-3, 1e-3]])          # one weight per residual

system = rowsolve.RowSystem(space, 1, [data, smooth])
system.save('system.npz')                  # the experiment; system.hash() is its identity
solution = rowsolve.solve(system, device=gsvk.device(1))
v = solution(x_query)                      # (n, n_ch) at positions
V = solution.grid(gx, gy)                  # (len(gx), len(gy), n_ch) on a tensor grid
```

- **`Term(name, x, residual, *, slots, payload, loss, consts, weight)`.**
  The residual program reads `E[j][c]`, slot j's derivative of channel c,
  where a slot is a tuple of axes (`()` the value, `(0, 0)` ∂²/∂x₀²).
  - Each residual's loss is ½r² unless given. The objective is Σ w ρ(r),
    and the Gauss–Newton weight is w·W (docs/LOSS.md).
  - The weight has one of the shapes (1, 1), (n, 1), (1, M) and (n, M), and
    is stored at the smallest that fits.
  - A NaN position masks its row.
- **`RowSystem(space, n_ch, terms)`** is immutable.
  - `arrays()` is a flat dict, `save` / `load` an npz file that loads without
    pickle.
  - `hash()` is SHA-256 over the arrays.
  - `check()` compiles every term's passes without a device and reports
    their tapes.
- **`solve(system, device=None, budget=None, stop=None)`.**
  - `budget` is `(steps, cg_iters)` per stage, coarsest first; its length is
    the number of stages.
  - `stop` is a `Stop(rel, window, max_rejects)`.
  - None for either selects the internal default (`rowsolve/solve.py`).
- **`Solution`** is called at positions or on a grid. `coefficients()` and
  `diagnostics` (per stage) hold the rest.

**Status: v1 built** (docs/ROWSYSTEM.md). A starting fit, a progress
callback, checkpointing and BPX come later.

## Install

```
pip install git+https://github.com/thomasgroenli/rowsolve.git
```

pip installs gsvk from its GitHub repository (`main`; the account needs
access to it) with gsvk's own dependencies. gsvk needs a Vulkan 1.2 driver.

## Tests

```
GSVK_TEST_DEVICE=1 python -m unittest discover -s tests -t .
```

- `test_system`: the row system's checks, arrays, file and hash.
- `test_solve`: one stage against dense references, the stop rules, the
  queries and the ladder.
- `test_losses`: the wrapped Gaussian against a float64 oracle and in a
  solve.
- `test_fit*`: every pass against the float64 oracle (`tests/oracle.py`),
  including the losses, the row weights and capture.

docs/FIT.md documents the passes, and docs/LOSS.md the losses and row
weights.
