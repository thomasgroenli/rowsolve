# The row system — design

**Status: built in all three repos; v1 re-validated on J9HBLGOS** (§5, §6). Every item was
ruled by the owner on 2026-11-24 and 2026-11-25 (§10). The exceptions are
the open items in §8.

This document replaces rowsolve's former DESIGN.md and parts of
cardiacrows' docs/ROWSOLVE.md (§9).

The stack, as the owner set it on 2026-11-24:

| Layer | Owns | Knows nothing of |
|---|---|---|
| **cardiacrows** | the builder: clip and domain → a RowSystem, written with gsvk's ops | how the system is solved |
| **rowsolve** | the RowSystem (its objective) and the solver | what any row means; cardiacrows (never imported) |
| **gsvk** | Programs and spaces as data; kernels over polynomial bases | derivatives as such, residuals, losses, weights |
| **volkano** | the Vulkan interface | everything above |

A RowSystem is a complete, solver-independent statement of one experiment,
held as plain arrays:
- **The rows** state only what is known: the wrapped Doppler readings, the
  physics and the wall.
- **The space** is the one the solution must lie in.
- **The solver** finds the best solution on that space, by its own internal
  means.
- **No Itoh rows**, and no reweighting inside the solve. Rows are the
  contract, and strategies are compared by the objective's value.

## 1. gsvk: programs as data

A `gsvk.Program` is a traced program stored as arrays. gsvk keeps attaching
no meaning to it.

**What a program reads.** It has three kinds of leaf:
- basis slots `E[j][c]`: basis j applied to component c;
- input values: payload columns, or a value such as a residual;
- named scalars `k.name`.

There is no position leaf, so anything that depends on position (1/r,
sin θ, cos θ, normals) travels in the payload.
- A slot is whatever basis the caller binds. That a slot is a derivative is
  decided above gsvk (§2.3).
- gsvk's internal word "jet" (`Derivatives.jet`, `PROG_MAX_JET`) means the
  (basis, component) entries a program reads. It is a candidate for renaming.

**Two kinds of program, and no form flag.** A program that reads basis slots
needs positions and coefficients, so it runs as a gather. A program that
reads only values runs elementwise, like a Map. gsvk checks the leaves when
a kernel uses a program. "Residual" and "loss" are roles that rowsolve
gives programs (§2.3).

**Saved form: arrays, with a pretty-printer.** Proposed layout:

| Array | dtype | Content |
|---|---|---|
| `opnames` | unicode | the op names this program uses |
| `op` | int16 (N,) | each node's op, an index into `opnames` |
| `args` | int32 (N, 3) | operands: node indices, or a leaf's (slot, component) / (input, column) / scalar index; −1 where unused |
| `lits` | uint32 | float32 literal bits |
| `outs` | int32 (M,) | output nodes |
| `scalars` | unicode | scalar names, in `k` order |

- **Versioning.** An op is identified by its name. The RowSystem header
  records gsvk's instruction-set version, and gsvk refuses an op it doesn't
  know. The names, not opcode numbers, are what keep old systems readable.
- **Composition.** A Program can be called inside another trace. rowsolve
  builds its passes this way: ρ(residual(E, p, k)) in the forward, the vjp
  through the loss, and w·ρ (§2.4).
- **Limits.** `check()` derives the kernels a client will build (forward,
  vjp, tangent, diagonal) and tests today's limits:
  - tape 512 ops, 32 literals, 256 registers (`gsvk/_trace.py`);
  - at most 64 (basis, component) entries and 16 scalars (`gsvk/_abi.py`);
  - at most 3 inputs per kernel (`gsvk/gather.py`).

  Binding fails on a limit whether or not `check()` ran. `check()` lets the
  author find out while writing the rows.
- **Digest.** A program's digest is the hash of its arrays (§2.1).

## 2. rowsolve: the RowSystem

### 2.1 Container and identity

- **In memory:** a flat dict of arrays during a process. **On disk:** an npz
  file. The keys are paths (`header/format`, `space/0/base`,
  `term/2/residual/op`, …), so the two map one to one.
- **Safe to load.** Every array is numeric or fixed-width unicode, so a
  system loads with `allow_pickle=False`.
- **Identity.** The hash is SHA-256 over the canonical arrays: for each key
  in sorted order, its name, dtype, shape and C-order bytes. It is not
  computed over the file, because npz zip entries carry timestamps.
  `hash(system) == hash(load(save(system)))`.
- **Immutable in v1.** No constants changed after building, no rows edited.
  A changed system is a new system with a new hash.

### 2.2 Header: the space

The header holds the space the solution must be found on, in full:
- for each axis, every part of gsvk's `Space1D`: `kv`, `pieces`, `table`,
  `stride` and `extent`;
- the channel count;
- the format version (`rowsystem/1`) and gsvk's instruction-set version.

| Key | Content |
|---|---|
| `kv` | the `KnotVector`'s `base` (float64, with its padded and ±∞ ghost knots). This fully defines the knot vector's semantics. |
| `pieces` | `(coef_period, order, degp1)` float64: the polynomial on each interval |
| `table`, `stride`, `extent` | which coefficient each interval's local function reads. They decide what neighbouring intervals share, and so the continuity. |

**Why the whole Space1D:**
- The same knots with different polynomials are a different experiment. The
  same knots and pieces with a different table are one too.
- Storing the basis makes the hash conservative. Two bases of the same span
  hash differently, but two different spaces never hash the same.

The coefficient set's size follows from the space. The header says nothing
about coarser levels: they are the solver's (§3).

**gsvk needs a data form for `Space1D` and `KnotVector`**, versioned like
the Program's. Neither has one today.

### 2.3 Terms

A term has n rows, each producing M residuals:

| Field | Content |
|---|---|
| `name` | for diagnostics |
| `x` | (n, ndim) float64: positions in the space's coordinates. A NaN position masks its row. |
| `payload` | (n, P) float64, read as `p[i]` |
| `slots` | J basis slots, each a chain of derivatives applied to the header's space, written as a tuple of axes: `()` the value, `(1,)` ∂/∂x₁, `(1, 2)` a mixed derivative. Stored as an int32 (J, S) array padded with −1. |
| `residual` | a basis-reading Program: (E, p, k) → M residuals, unitless (§4.3) |
| `loss` | none (½r² for every residual), one value Program for all residuals, or one per residual (none for ½r²): (r, p, k) → ρ or (ρ, W) |
| `consts` | {name: float64}, read as `k.name` |
| `weight` | float64 with shape (1,1), (n,1), (1,M) or (n,M), stored at the smallest that fits |

- **Slots name transforms, not bases.** rowsolve applies each chain to
  whichever stage's space it is solving on. A concrete basis can't be stored
  in the RowSystem, because the space changes from stage to stage while the
  transform stays the same.
- **Weights** are finite and ≥ 0, and a weight of 0 turns its residual off.
  rowsolve passes a (1,·) weight as scalars and an (n,·) weight as payload
  columns.
- **rowsolve checks the shapes:**
  - the residual reads only slots, the payload and the constants;
  - each loss returns ρ or (ρ, W);
  - the weight's shape matches (n, M);
  - the term fits the kernel limits.

### 2.4 The objective

    L = Σ_terms Σ_i Σ_m  w_im · ρ_m(r_im),     Gauss–Newton weight w_im · W_m(r_im)

**rowsolve applies the weights generically** (ruling A), in four places
(docs/FIT.md):
- w·ρ in the loss;
- w·ψ as the backward seed, with ψ = ρ′(r);
- w·W·y in the hvp;
- √(w·W)·J in the diagonal.

A ½r² term is ½·w·r², with seed w·r and W = w. It needs no loss program,
and costs one multiply.

**Measured against today's form**, in which √w is folded into the residual
and the loss's period (2026-11-24, finest level, the same coefficients). A
was built from today's terms by replacing √w with a literal 1.0, with every
term on the loss path:

| | In vivo J9HBLGOS | CFD phantom (venc 0.585) |
|---|---|---|
| Same objective (relative difference) | loss 2.5e-9, hvp 1.6e-7, diagonal 1.3e-7 | loss 6.0e-9, hvp 1.2e-7, diagonal 8.3e-8 |
| End to end, A/B per GN step | **1.0044** (60 × 60 Jacobi; order A, B, B, A, three times) | **0.9986** (30 × 60, two runs each) |
| Kernel times summed per GN step, A/B (A/A control) | 1.012 (1.0003): Doppler forward +4%, backward +2.6% | 0.998 (0.9997) |

## 3. rowsolve: the solver

**The solver owns everything about how it reaches the solution:** stages,
BPX, V-cycles, preconditioners, CG, damping.
- None of it appears in the RowSystem. Another solver accepts the same
  system and must return a solution on the same space.
- Coarse stages come from the header's finest knot vectors by knot removal.
  `gsvk.prolongation` accepts any nested pair (gsvk/transfers.py), so the
  builder needn't choose counts that halve.

**v1** is the validated recipe (Gauss–Newton–LM, PCG with Jacobi at floor
1e-2), solved coarse to fine. Each stage starts from the previous stage's
fit, prolonged exactly. The first starts from zero.
- **Jacobi is v1's only preconditioner** (owner, 2026-11-25). BPX is
  removed. It is another preconditioner choice that can be added later.

**Options.** Names are provisional:

```python
solution = rowsolve.solve(system, device=gsvk.device(1), budget=None, stop=None)
v = solution(x)                  # positions (n, ndim) in the space's coordinates → (n, n_ch), SI units
V = solution.grid(t, r, theta)   # one coordinate array per axis → (*shape, n_ch)
```

- **`budget` and `stop`** are exposed. `None` selects an internal rule,
  still to be decided (§8).
- **`device`** is in v1.
- **After v1:** a starting fit, a progress callback, checkpointing to disk.
- **The solution** is queried by calling it at positions or on a grid, in
  the space's own coordinates. cardiacrows wraps it for world-coordinate
  queries.

## 4. cardiacrows: the builder

### 4.1 Coordinates and channels

**The grid is the scan's own grid**, chosen by the builder from the probe's
geometry. v1 needs only the first row, because J9HBLGOS is a sector scan:

| Scan | Grid | Jacobian J |
|---|---|---|
| Phased-array sector (v1) | (t, r, θ), apex at the probe; x = r sin θ, z = r cos θ | r |
| Curvilinear (later) | (t, r, θ) from the virtual apex at the array's centre of curvature, with r starting at that radius | r |
| Linear (later) | (t, x, z) | 1 |

- The scan's samples lie on the grid, so its resolution and the space's
  match: a cell's width r·Δθ grows with depth, as the beam does.
- The apex (r = 0) lies outside the domain.
- **In 3D,** range plus two steering angles, α = atan(x/z) and β = atan(y/z):
  - the beam direction is ∝ (tan α, tan β, 1);
  - J = r²·sec²α·sec²β/(1 + tan²α + tan²β)^(3/2);
  - it has no singularity anywhere in the pyramid, unlike spherical
    coordinates, whose singular axis lies on the centre beam;
  - in 2D it is exactly (r, θ);
  - whether it matches a 3D scanner's beam grid depends on how that scanner
    defines its two steering angles.
- An earlier ruling chose a gnomonic grid (z, u = x/z). It was replaced on
  2026-11-25: gnomonic matches neither sector scans exactly (range samples are
  arcs) nor linear ones (parallel beams).

**Cartesian channels.** The channels are v_x and v_z (v_y in 3D) and the
kinematic pressure p, all in SI units.
- The physics is the Cartesian equations with the grid's chain-rule
  factors, and none of the curvature terms that polar components need.
- Each grid supplies only its factors in the payload, and its Jacobian for
  Δμ (§4.3).
- The Doppler reading becomes a direction-cosine combination.

**One physics program serves every grid** (owner, 2026-11-25). It reads
the grid through the map's inverse Jacobian A = ∂ξ/∂x (d × d), carried per
point in the payload. With ξ the grid coordinates, the program forms

    ∂ᵢ f = Σₐ Aₐᵢ ∂ₐ f

The physics has first derivatives only (the momentum is inviscid, ruling
21), so in 2D it reads four slots: the value, ∂t, ∂₁ and ∂₂. In 3D it reads
five.

| Grid | A (rows ξ, columns x, z) |
|---|---|
| Polar (r, θ) | [[sin θ, cos θ], [cos θ / r, −sin θ / r]] |
| Cartesian (x, z) | I |

- **Time** isn't mapped: the probe is fixed during a clip, so ∂t at fixed
  ξ is ∂t at fixed x.

### 4.2 Units

**Every residual is unitless**, so that a weight ratio means a balance of
pull (owner, 2026-11-24). U (m/s) and L (m) are fixed recipe constants, not
derived from the clip or the box, and T = L/U. They sit in the programs'
constants, so the hash covers them.

| Family | Residual | Loss |
|---|---|---|
| Doppler | (b·v − s) / U, where b = ±(sin θ, cos θ) is the beam direction, its sign following the clip's Doppler convention | wrapped: period 2·vNyq/U, τ (recipe 0.10) |
| Continuity | (L/U) · ∇·v | ½r² |
| Momentum, each component | (L/U²) · (∂t v + (v·∇)v + ∇p), inviscid (ruling 21) | ½r² |
| No-penetration | (n·v − n·v_wall) / U | ½r² |
| Censored | (b·v) / U, at samples with no reading | stopband: ½·max(\|wrap(r, m)\| − cut·m/2, 0)², m = 2·vNyq/U, `cut` a fraction of vNyq |

**The stopband loss** says only that the aliased velocity along the beam
lies in the clutter filter's stopband, |wrap(v_r, 2·vNyq)| ≤ cut·vNyq.
- Its dead zone repeats every 2·vNyq, as the Doppler phase does. A velocity
  near ±2·vNyq reads as zero and is filtered the same, so it costs nothing.
- Above vNyq the loss pulls up, toward the next dead zone, not toward zero.
  The split is at vNyq, the same branch choice the wrapped Doppler loss
  makes.
- ρ'' is 0 in a dead zone and 1 outside, so W = 1 bounds it (rowsolve
  docs/LOSS.md).

Today's box-derived `Lh` goes. It made the physics weight scale with Lh².

### 4.3 Weights: every family is a quadrature

    w_i = scale_f × q_i × Δμ_i

| Factor | Meaning |
|---|---|
| `scale_f` | the family's global weight, set by the user |
| `q_i` ∈ [0, 1] | the value's quality, computed internally |
| `Δμ_i` | the unitless share of the family's domain that row i stands for, measured in the grid's coordinates: the domain's measure divided by how densely it is sampled, made unitless with L and T |

**Every family is an integral over its own domain**, and its rows are
quadrature points. Sampling more densely makes the integral more accurate
without changing its weight.
- Repeating every Doppler reading must not double Doppler's pull, and
  doubling the collocation points must not double the physics'. The same
  rule holds for both (owner, 2026-11-24).
- So Δμ normalises a family's sampling density. It also keeps `scale`
  meaning the same across clips with different frame rates, range spacing
  or beam counts.
- **Accepted consequence:** a family's weight grows only with the size of
  its domain. A higher frame rate over the same heartbeat adds no Doppler
  weight, even when its readings carry independent noise.

**The measure is the grid's** (owner, 2026-11-25): every family integrates
over dt·dr·dθ, not over physical area.
- The two differ by λ = 1/J (1/r on the polar grid). λ multiplies every
  family alike at each place, so it leaves the balance between data and
  physics within a cell unchanged. It only decides which depths win where
  regions compete for shared coefficients.
- With the grid's measure, every cell, and so every coefficient, gets equal
  say.
- Physical area would give deep regions more say, up to 4× from 3 to 12 cm.
- The same measure must hold for every family. Physics on the grid's
  measure with Doppler on physical area would weaken the physics relative
  to the data as depth grows.
- The objective therefore depends on the grid's coordinates. That is
  consistent with the space being part of the experiment (§2.2).
- On a linear scan's (x, z) grid, J = 1 and the two measures coincide.

| Family | q_i | Δμ_i (2D + t, polar grid) |
|---|---|---|
| Doppler | (var_∞ / var) × p_blood | Δr·Δθ·Δt / (LT): the scan cell; repeated readings at one position share it |
| Physics | 1 | vol_grid(D) / n / (LT), where vol_grid(D) is the domain's measure in (t, r, θ); the same for every point |
| No-penetration | 1 | (ds / r)·Δt / T, where ds is the physical boundary length the point stands for. An arc length in (r, θ) isn't defined, because θ has no units, so the physical length is divided by J. |
| Censored | 1: there is no reading to be precise about | Δr·Δθ·Δt / (LT): the scan cell, as Doppler's |

The Doppler quality:
- var = (1 − ρ²)/(2Nρ²) with ρ = ρ_s·SNR/(1 + SNR). Here ρ_s is blood's own
  coherence, N the packet size and p_blood the posterior that the sample is
  blood.
- var_∞ = (1 − ρ_s²)/(2Nρ_s²) is the variance as SNR → ∞.
- So q = 1 means "as precise as this clip's blood can be, and certainly
  blood".
- This replaces `clip.phase_weights`' normalisation to a median of 1.

In 3D the same rules hold with the grid (r, α, β): Doppler Δμ = Δr·Δα·Δβ·Δt,
and the boundary's physical area is divided by its J.

### 4.4 v1 families

| Call | Term | Weight shape |
|---|---|---|
| `add_doppler(scale, colorflow)` | one residual; payload: s and the beam direction b | (n,1) |
| `add_physics(colloc, continuity=, momentum=)` | one merged term: continuity and the momentum components for the dimension | (1,M): each equation's scale × the common Δμ |
| `add_continuity(scale, colloc)`, `add_ns_x/z(scale, colloc)` | one term each, M = 1, for an equation used alone or at its own points | (1,1) |
| `add_no_penetration(scale, boundary)` | one residual at the boundary points; payload: n and n·v_wall | (n,1) |
| `add_censored(scale, clip, domain, cut)` | one residual at the censored samples inside the domain (no reading: coherence ≤ the Doppler's threshold, and power below 3 dB over the noise floor); payload: b | (1,1) |

- **Merging only by request.** `add_physics` evaluates the bases once per
  point, and the tracer deduplicates shared subexpressions. Separate calls
  stay separate terms.
- **The censored cut is a fraction of vNyq** (owner, 2026-11-25): the
  clutter filter's stopband, required, with no default. 0.27 is the old
  recipe's value, not a measured one.
- **Not in v1:** no-slip, optical flow, B-mode, tissue and wall image. Itoh
  rows are gone for good.

**Collocation.** `from_boundary(domain, n)` takes the flow domain (scattered
boundary points with velocity and normal: a curve in 2D, a mesh in 3D, over
time).
- It returns n points spread evenly in grid coordinates (t, r, θ) inside
  the domain, so each cell gets the same number of points on average. Each
  point carries the same Δμ.
- **Known limitation:** random points leave about e^(−n/cells) of the finest
  cells empty, and fits were measured running away in cells with neither
  data nor physics. The generator gets refined later.

### 4.5 The phantom

**Deferred** until the first in vivo results have been checked. On its
Cartesian grid (J = 1) it would share the physics, with only the chain-rule
factors changed. Its wall-image rows aren't a v1 family.

## 5. Re-validation

v1 changes five things at once from the measured recipe:
- the grid: polar (t, r, θ), instead of Cartesian (t, x, z);
- the channels: Cartesian (v_x, v_z), instead of polar (v_r, v_θ);
- the weights: quadrature in the grid's measure with unitless rows,
  instead of masses relative to Doppler;
- the families: censored rows and no-slip are dropped (censored rows
  rejoined afterwards, ruling 19);
- the viscosity: ν is now physical, instead of ν·Lh.

The baseline on J9HBLGOS (no Itoh, coarse to fine):
- The jet's peak on the fit's own branch is 1.011–1.012.
- The coarse-to-fine minimum has a lower objective than the minimum in the
  Itoh fit's basin (4430.4 against 4448.3, BPX).
- Jacobi in the ladder reached 4410.3 against BPX's 4482.6, in 88 s against
  103 s.

v1 is checked against the coarse-to-fine fit:
- the peak ratio in the jet region (f17–20);
- the share of high-weight samples on the same wrap branch;
- the video.

The phantom follows only after that.

**Measured 2026-11-25.**
- **Settings.** v1 on the polar grid: 49 × 81 × 78 coefficients, cells 30 ms
  × 1.2 mm × 0.02 rad, 190,616 collocation points (2 per cell on average),
  the default ladder (4 stages, 100/100/100/400 steps × CG 60) with Jacobi.
  The scales were chosen to give each family the validated recipe's total
  weight relative to Doppler: Doppler 1.0, continuity and momentum 0.02876,
  no-penetration 0.02839; ν 9.09e-5 m²/s. The solve took 73 s.
- **Results:**

| | Own-branch peak, f17–20 | Branch disagreement vs baseline (high-weight samples, overall / f17–20) | Cavity maxima without data within 2 mm |
|---|---|---|---|
| Baseline (coarse to fine, BPX) | 1.011 | — | 11/41 frames, at most 0.60 m/s |
| **v1** (Doppler, physics, no-penetration) | **1.012** | 0.15% / 0.42% | **41/41 frames, up to 1.58 m/s** |
| v1 + no-slip (diagnostic) | 1.009 | 0.12% / 0.32% | 28/41, up to 1.17 m/s |
| v1 + no-slip + censored rows (diagnostic) | 1.008 | 0.12% / 0.31% | 10/41, at most 0.41 m/s |
| v1 + censored rows (`add_censored`, cut 0.27) | 1.011 | 0.15% / 0.42% | 40/41, up to 1.55 m/s |

- **What it shows.**
  - The jet's magnitude and the wrap branches carry over to the new grid,
    channels, weights and units.
  - Without no-slip, the field runs away beyond the imaging sector, near
    the apex end of the cavity (θ ≈ −0.99, r ≈ 1.5–1.8 cm, where there is
    no Doppler data). Nearly inviscid flow with free-slip walls leaves
    rotational motion there unconstrained.
  - Without censored rows, it also runs away at low-coherence samples inside
    the sector.
  - Censored rows alone don't hold the region beyond the sector, where
    there are no samples to censor: 26/41 frames still have their cavity
    maximum there (θ ≈ −0.98). With no-slip, with or without censored rows,
    none do.
  - No censored row ends with the model above vNyq: all 991,872 sit on
    branch 0, 85.5% in the dead zone and the rest at most 0.92·vNyq.
  - Censored rows are a v1 family (`add_censored`, 2026-11-25). No-slip
    stays a diagnostic (scratch, not in the repos); whether it joins is the
    owner's call.
  - The censored scale in the run, 0.5968, is the clip's median Doppler
    quality: each censored row weighs a median Doppler row, as in the
    diagnostic and the old recipe.

## 6. Build order

1. **gsvk** (built, branch `program-data`): Program as data (arrays,
   printer, versioning, `check()`, a call inside a trace); data forms for
   `Space1D` and `Space` (gsvk docs/PROGRAM.md, SPACES.md §3.5).
2. **rowsolve** (built, branch `rowsystem`): the RowSystem (dict and npz,
   hash, validation, `check()`), the weighted objective (§2.4),
   `solve(system)` with the stage ladder inside (knot removal, exact
   prolongation, Jacobi), and the solution's queries.
3. **cardiacrows** (built, branch `rowsystem`): the polar space and its
   chain rule, the v1 families, `from_boundary`, q and Δμ.
4. **J9HBLGOS v1** against §5.
5. **The phantom.**

**rowsolve's and cardiacrows' new branches remove everything not carried
forward** (owner, 2026-11-25): code, tests, docs, scripts, notebooks,
examples and references.
- No deprecated paths remain beside the new ones, so a branch shows only
  the active components.
- Removed work stays in main's history.

**gsvk is a primitives library** and keeps its general features for future
clients. But no reference to this application (cardiacrows, rowsolve, in
vivo, the phantom, vkjet, Doppler) stays in gsvk: today there are 80 such
lines in 12 files, in docs, a few modules and one test.

## 7. What v1 leaves for later

- A starting fit, a progress callback, checkpointing.
- BPX, as another preconditioner choice.
- A better collocation generator.
- More families.
- Grids for other scan geometries: curvilinear, linear, 3D (r, α, β).
- The phantom.
- Renaming gsvk's "jet".

## 8. Open

- **Slot vocabulary: settled by the build as derivative chains.** An
  integral can't be a slot. `Space.integral` gives a space with another
  coefficient set and a transform of the coefficients, so it isn't a basis
  over the solution's coefficients, which every slot must be.
- **The solver's default budget and stopping rule** (`None`).
- **v1's values:** U and L (for example 1 m/s and 0.1 m), τ and n. The
  scales, the time cell and the censored cut are cardiacrows Recipe's
  defaults since ruling 20.
- **What the solution reports beyond its queries:** per-term losses by
  name, residuals, save and load.
- **How cardiacrows chooses the space:** cell sizes per axis, order, and the
  box in (t, r, θ).

## 9. What this supersedes

**rowsolve's former DESIGN.md** (removed on the `rowsystem` branch):
- §2: a caller-built `Field` and `Term`s → the RowSystem.
- §9.1: derivative tuples → slots as space transforms.
- §9.2: weights inside the program (`k.w`) → explicit weights (§2.4).
- §9.3: coarse knots plus `levels` → the finest space in the header, with
  stages inside the solver.
- §2: `cell_samples`' 1/√k weighting → Δμ.
- §6: the per-step callback → after v1.
- §4: BPX and the non-nested `top` space → removed; BPX returns as a
  preconditioner choice later.

**cardiacrows docs/ROWSOLVE.md:**
- D1: positions in (t, x, z) → the scan's own grid: polar (t, r, θ) in v1.
- D3: `PhysicsFamily` → `add_physics` alongside the separate calls.
- D4: identity → the RowSystem hash.
- D7: no row file → npz.
- D8: Itoh by default → no Itoh.
- D6 (dynamic rows dropped) stands.

## 10. Rulings (owner, 2026-11-24)

1. The stack: cardiacrows prepares the rows → rowsolve solves (GN–CG,
   Jacobi, stage ladder) → gsvk drives the splines → volkano talks to
   Vulkan.
2. gsvk traces arbitrary programs. rowsolve relays and optimises rows
   without knowing what they mean. cardiacrows writes the rows with gsvk's
   ops. rowsolve never imports cardiacrows.
3. The RowSystem is rowsolve's concept, and the Program is gsvk's.
4. Weights multiply the loss (A): the residuals are unitless, and the
   performance cost is negligible (§2.4).
5. gsvk deals in polynomial bases, not jets. Slots are space transforms
   named in the term.
6. gsvk has no program forms. Residual and loss are rowsolve's roles.
7. The Program is saved as arrays with a pretty-printer. Ops are versioned
   by name and unknown ones refused. A Program can be called inside a
   trace. `check()` tests the limits early.
8. The header carries the full `Space1D` of every axis. The space is part
   of the experiment. Reaching it is the solver's job.
9. A dict in memory, an npz file on disk, the hash over the arrays.
   Immutable in v1.
10. Weight shapes (1,1), (n,1), (1,M) and (n,M). `add_physics` merges
    equations only when asked to.
11. `budget` and `stop` are solver options, with a `None` default. Device
    choice is in v1. A starting fit, a callback and checkpointing come
    later.
12. `scale` is a family's global weight. The quality q in [0, 1] is
    computed internally. The Doppler quality is (var_∞/var) × p_blood.
13. `from_boundary(domain, n)`: n points in total, spread evenly in grid
    coordinates, each with the same Δμ.
14. The grid is the scan's own grid, with Cartesian velocity channels:
    polar (t, r, θ) for v1's sector scan, other geometries later (2026-11-25;
    this replaces a gnomonic grid ruled the day before).
15. All rows unitless, with U and L fixed recipe constants.
16. Every family is a quadrature, w = scale × q × Δμ, with Δμ in the grid's
    measure for every family (λ = 1/J; 2026-11-25).
17. The v1 families are Doppler, physics and no-penetration. The phantom
    waits for the in vivo results.
18. One physics program serves every grid, reading the map's inverse
    Jacobian A from the payload (2026-11-25; ∇²ξ went with the viscous term,
    ruling 21).
19. Censored rows join the v1 families (extends 17). Their cut, the clutter
    filter's stopband, is a fraction of vNyq, not a velocity (2026-11-25).
20. cardiacrows Recipe has defaults (2026-11-27): Doppler 1.0, censored
    0.596784 with cut 0.27, continuity 0.0287592, momentum 0.000287592
    (a hundredth of continuity), no-penetration 0.028392, blood's
    viscosity 3.5e-6 m²/s (until ruling 21), 15 ms time cells. At
    continuity's scale, 2D momentum pulled the fitted speed 11–18% below
    the readings: a scale-down, not a blur,
    largest where the Doppler weight is smallest, and not removed by
    viscosity, out-of-plane slack terms or residuals divided by the local
    speed. With these defaults the fastest 2% of readings are reproduced
    at 0.956 and 0.932 on J9ACMCA0 and HFRUS107_img24 (0.890 and 0.821
    before), with no growth away from the readings. add_censored's cut
    stays required; only the Recipe supplies one.
21. The momentum is inviscid, Euler's (owner, 2026-12-08): no viscous term
    and no viscosity parameter. The walls carry only no-penetration, the
    inviscid boundary condition (a viscous term needs no-slip), and blood's
    viscosity is unresolved at the cells' scale (cell Reynolds number about
    170). On J9HBLGOS at the Recipe's defaults, removing ν∇²v at blood's ν
    left the fit unchanged (own-branch peak 0.9941 against 0.9940, slope
    over good readings 0.9729 against 0.9730, the field 2 mm from a good
    reading at most 1.51 m/s in both) and the relative pressure within 4%
    of its rms (correlation 0.9992). The viscous term was 8% of convection
    at the collocation points. It cost little: the physics went from seven
    slots to four, and the hvp from 7.88 to 7.83 ms.
