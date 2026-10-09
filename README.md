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
result = rowsolve.solve(field, [data, smooth], rowsolve.GaussNewton(steps=30, cg_iters=24))
y_fit = result(x)                       # (n, n_ch); result.dx(0)(x) for a derivative
```

Status: `Field`, `Term`, `cell_samples` and the Gauss–Newton solve with a
Jacobi-preconditioned CG are built; BPX is next (DESIGN.md §8).

## Tests

```sh
python -m unittest discover -s tests -t .      # device $GSVK_TEST_DEVICE (default 0)
```
