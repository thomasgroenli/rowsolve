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

Status: `Field`, `Term`, `cell_samples`, the Gauss–Newton solve and its
preconditioners (Jacobi, BPX, including a non-nested `top` space) are
built, and the CFD phantom runs (`examples/cfd_phantom.py`). Next: the
gsvk gaps of DESIGN.md §7.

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

**Float32 within a step.** Each CG solve runs in float32, so on a stiff
problem (a penalty whose second derivatives make H span five orders) its
true residual stops at about ε·‖H‖·‖x‖ however many iterations run; the
next Gauss–Newton step starts from the true gradient and refines further.
On a 64² penalty-dominated fit, BPX with 24 iterations left 73%, 39% and 4%
of the loss gap after 1, 3 and 10 steps, where Jacobi with 60 left 99%.

## Examples

```sh
python examples/cfd_phantom.py --device 2      # the CFD phantom: about 10 min on a 3090
```

## Tests

```sh
python -m unittest discover -s tests -t .      # device $GSVK_TEST_DEVICE (default 0)
```
