# rowsolve

Gauss–Newton fits of tensor-product splines with a BPX multilevel
preconditioner, as a client of [gsvk](../../gsvk): the field and its
derivatives, the residual programs, the CG vector work and the transfers
all run as gsvk primitives. rowsolve holds the solver's policy and no
Vulkan, kernel or basis code. DESIGN.md has the design and its decisions.

```sh
pip install -e .        # needs gsvk (pip install -e ~/gsvk)
```

```python
import gsvk, rowsolve
KV = gsvk.KnotVector

field = rowsolve.Field([KV(tx), KV(ty).left_pad(3).right_pad(3)], order=4, levels=3, n_ch=2)
data = rowsolve.Term(lambda E, p, k: [k.w * (E[0][0] - p[0])], x, payload=y, consts={'w': 1.0})
smooth = rowsolve.Term(lambda E, p, k: [k.w * E[0][0], k.w * E[1][0]],
                       rowsolve.cell_samples(field, k=2), jet=[(0, 0), (1, 1)],
                       consts={'w': 1e-2 / 2 ** 0.5})
result = rowsolve.solve(field, [data, smooth],
                        rowsolve.GaussNewton(steps=30, cg_iters=24, precond=rowsolve.BPX()))
y_fit = result(x)                       # (n, n_ch); result.dx(0)(x) for a derivative
```

A residual's loss is ½r² unless its term gives another (docs/LOSS.md):
`rowsolve.losses` has vkjet's wrapped Gaussian for aliased readings and the
cosine. The period and temperature can come from the payload or constants,
and a constant changes without a recompile:

```python
doppler = rowsolve.Term(lambda E, p, k: [E[0][2] - p[0]], x, payload=readings,
                        consts={'tau': 0.1},
                        loss=lambda r, p, k: rowsolve.losses.wrapped(r, 2 * venc, k.tau))
```

Status: `Field`, `Term` (with per-residual losses), `cell_samples`, the
Gauss–Newton solve and its preconditioners (Jacobi, BPX, including a
non-nested `top` space) are built, and the CFD phantom runs
(`examples/cfd_phantom.py`), unwrapped or with raw aliased readings. In
vivo parity with vkjet is reached (below). Next: cardiacrows on rowsolve's
API, and the remaining gsvk gaps of DESIGN.md §7.

**In vivo** (cardiacrows' accepted recipe on clip JA9EJG9O: 1.5M wrapped
Doppler rows at τ = 0.10, 5.3M Itoh pair rows, B-mode and optical flow,
polar continuity and Navier–Stokes at k = 2; 64×80×88 cells): cardiacrows
builds the rows and `scripts/fit_rowsolve.py` there states each family as
a rowsolve term, held to vkjet's row oracle by its tests. 35 steps of 12 CG
iterations with BPX on an RTX 3090: rowsolve 8.0 s (0.11 s a step after 4 s
of setup), vkjet 37.4 s (20 s of setup, 0.47 s a step). The wrapped-back
branch panels and the videos agree; parity was judged on them (owner,
2026-10-19), as the losses belong to different objectives.

**The CFD phantom** (vkflow's flow5 recipe, production path: 1M unwrapped
velocity and 1M wall-image rows, Navier–Stokes, continuity and optical flow
at k = 2 nodes in 3.25M occupied cells, 48³×80 cells, 105 steps of 24 CG
iterations with BPX), on an RTX 3090, against vkjet on the same recipe:

| | vkjet | rowsolve |
|---|---|---|
| Solve | ~649 s | 593 s |
| Diastole u/v/w (shell) | .938/.857/.996 (.601/.431/.976) | .943/.875/.996 (.642/.487/.977) |
| Systole u/v/w (shell) | .917/.912/.988 (.868/.839/.967) | .921/.917/.989 (.881/.853/.970) |

The objectives differ (clamped boundaries and Latin-hypercube nodes in
rowsolve, periodic bases with clamped x and pcg32 nodes in vkjet), so the
losses (277.4 and 223.3) are not comparable; the scores are.

**With raw aliased readings** (`--venc 0.308 --tau 0.25`, vkflow's
`flow5_vkjet_video.py --venc 0.308 --tau 0.25`): the velocity rows carry
wrap(V_z, venc) and the wrapped-Gaussian loss, nothing unwraps them before
the solve, and 6.4% of them are aliased (up to 2.5 wraps at peak systole).
Same budget, RTX 3090s:

| | vkjet | rowsolve |
|---|---|---|
| Solve | 638 s | ~650 s* |
| Lumen samples on the correct wrap branch | 96.72% | 96.93% |
| Diastole u/v/w (shell) | .568/.346/.422 (.309/.093/.154) | .591/.386/.444 (.365/.096/.140) |
| Systole u/v/w (shell) | .204/.017/.149 (.065/−.095/−.045) | .225/.054/.184 (.093/−.039/−.038) |

\* 12.9 s for the first step and 6.1–6.2 s for each after, on an idle 3090
(a clean run cut off at step 70; the full run shared its GPU with tests and
took 677 s). That is slower per step than the unwrapped path (593 s), where
the data rows are one term; here they are two (wrapped velocity, plain wall
image), which is the likely cost, not yet measured.

Both are far below the unwrapped path. The branch has to be decided inside
the solve, and vkflow supplies that with Itoh pair rows (`--itoh-k`, linear
rows on neighbour pairs, which rowsolve can state as a term), which neither
run has. The comparison is of the loss: on gsvk's terms it gives vkjet's fit
or slightly better.

**Float32 within a step.** Each CG solve runs in float32, so on a stiff
problem (a penalty whose second derivatives make H span five orders) its
true residual stops at about ε·‖H‖·‖x‖ however many iterations run; the
next Gauss–Newton step starts from the true gradient and refines further.
On a 64² penalty-dominated fit, BPX with 24 iterations left 73%, 39% and 4%
of the loss gap after 1, 3 and 10 steps, where Jacobi with 60 left 99%.

## Examples

```sh
python examples/cfd_phantom.py --device 2      # the CFD phantom: about 10 min on a 3090
python examples/cfd_phantom.py --venc 0.308 --tau 0.25   # raw aliased readings, wrapped loss
```

## Tests

```sh
python -m unittest discover -s tests -t .      # device $GSVK_TEST_DEVICE (default 0)
```
