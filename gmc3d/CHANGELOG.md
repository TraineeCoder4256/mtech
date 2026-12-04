# gmc3d changelog

Every push to `3d-gmc` gets a version, written in `VERSION` and tagged
`v<version>` in git. The first number is the stage (2.0 = anisotropic
scattering). Within version 1 the middle number is the area (1.1 mesh
tallies and the easy tally items, 1.2 sources, 1.3 multi-filter tallies,
1.4 geometry, 1.5 the medium tally items; renumbered 29 Oct 2026); the
last counts pushes within it.

## v2.2.8 (4 Dec 2026): collisions-replaced is a report figure

No code change. Blueprint decision 1 clarified: the ">= 3 collisions
replaced per step" condition is judged per (material, group) on
mgreflector and mgmix, and never fails a problem (mg8 averaged 2.18 by
design). GAPS.md is unchanged.

## v2.2.7 (4 Dec 2026): v3.2 decisions in the blueprint

No code change. `V3_BLUEPRINT.md` section 5.3a records the v3.2 decisions
(Phani asked Innovation to take them): conditional go for Design B, mesh
cap now with a q-axis profile table later (no walk-point output), the
interface v3 output layout, gate3 tolerances, data ranges, held-out sets,
families, success bar, Design A trigger. GAPS.md is unchanged.

## v2.2.6 (3 Dec 2026): blueprint version check

No code change. The blueprint's start-up check now expects `VERSION` 2.2.6
(it said 2.2.4, which v2.2.5 had already moved past). GAPS.md is unchanged.

## v2.2.5 (3 Dec 2026): blueprint for a local-git build

No code change. `V3_BLUEPRINT.md` now tells the implementer to work in local
git only: check the tree is clean at 2.2.4, create a local branch
`v3-multigroup`, commit there, never push or touch a remote. GAPS.md is
unchanged.

## v2.2.4 (3 Dec 2026): Stage 3 blueprint

No code change. `V3_BLUEPRINT.md` is the implementation spec for Stage 3
(multigroup), written so any developer or model can build it without
Claude's memory: v3.0 plain-MC multigroup work packages WP1-WP10 (with
WP1b nuclide mixtures summed as OpenMC MG does at start-up, and WP1c
`Cell.density`), done-tests D1-D9, the exact mixture rule with OpenMC
v0.16.0 source references, and specs for v3.1-v3.5 (the Design B ball
step and its model). GAPS.md now records a gap found while writing it:
OpenMC `Cell.density` is silently ignored.

## v2.2.3 (20 Nov 2026): handover notes

No code change. The project is moving to another AI, so `handover/` now
holds what a newcomer needs without Claude's memory: `HANDOVER.md` (the
method, the stages, every version with its commit, results, what waits on
Phani, the working rules and gotchas) and plain-markdown copies of the
5-stage SRS, the Version 1 SRS and the v3 multigroup plan. GAPS.md is
unchanged (nothing implemented).

## v2.2.2 (17 Nov 2026): gpubench compares the network on CPU and GPU directly

Phani asked for a CPU against GPU timing. gpubench's race (part 5) now
also runs the same default network on the CPU (fp32, and fp32 with 8
batches in flight) next to the GPU rows, in the same session and on the
same problems, so seconds and FOM compare directly. Smoke-tested on the
CPU (sphere, 5k x 8, one seed).

## v2.2.1 (16 Nov 2026): one GPU bench command, model options everywhere, walk fix

- `python run.py gpubench --device cuda` (checks/gpubench.py) measures
  everything the GPU changes in one go, into one folder: the machine; the
  CUDA-only unit tests (tests/test_models_m23.py, m24); Development's
  model bench (every family, v1 and v2, every option, 1k-1M draws per
  call); gate2 for cvae_v2_seed0 in fp32 and in graphs + fp16; and a race
  against OpenMC (same session, 3 seeds, median FOM) on sphere, slab,
  cask, curved and tilted with the network on the GPU four ways: fp32;
  fp32 with 8 batches in flight; + overlap; graphs + fp16 + 8 in flight +
  overlap. `--parts` picks parts, `--seeds`, `--particles`, `--batches`.
  Smoke-tested on the CPU (parts 1 and 5, tiny sizes); never on a GPU.
- Every run.py command that loads a model takes `--precision
  fp32|tf32|fp16`, `--compile` and `--graphs` (m2.4's models.load
  options; only non-default ones are passed) and warms the backend up
  (compile / CUDA graph capture) before anything is timed. race also
  warms up any backend with warmup(), and takes per-contender run options.
- `--overlap` now works with the trained models (m2.4's submit/collect).
  CPU check: cask with an anisotropic P1 law, network, 20k x 4: 130 calls
  -> 70 with 4 in flight + overlap, leakage 0.005924 +- 0.000199 against
  0.005862 +- 0.000208.
- **Fix** (found by Development): `core/scattering.sample_mu` had no branch
  for an isotropic law row, so the exact anisotropic walk asked about one
  looped for ever. It now returns a uniform cosine. No production effect:
  the driver never sends such rows to the walk. tests/test_iso_row_v221.py.

## v2.2.0 (16 Nov 2026): GPU-ready transport and training command

Phani (16 Nov): make the code GPU-compatible wherever possible, ML side
first, and use the GPU at full speed; transport may stay on the CPU.
Split agreed with Development: training and inference speed in
ball/models/ (m2.3 training on a device, m2.4 fast inference), the
driver side here.

- **Several batches in flight** (`transport.run(in_flight=k)`,
  `run.py ... --in-flight k`): k statistical batches run as one, each
  with its own particles, streams, source sites and chunks, so the answer
  is unchanged; the backend gets calls k times bigger. A GPU costs 5x more
  per draw at the slab's ~2.4k requests per call than at 100k (6 Oct).
  Slab, network on CPU, 8 x 100k: 374 calls -> 52, transport 17.1 ->
  14.5 s.
- **Overlap** (`overlap=True`, `--overlap`): the particles are split in
  two halves; while the backend draws for one (submit), the CPU tracks
  the other, then collects. Used only with a backend that has
  submit/collect (Development's m2.4); otherwise plain calls as before.
- Bit for bit: with the exact walk, in_flight 1, 3, 4 and 4 + overlap give
  identical tallies, error bars and counters to v2.1.10 on sphere, cask,
  slab, tilted, an anisotropic sphere and a point-detector problem, 3,000
  particles x 6 batches (uneven chunk split, a short last group):
  `runs/2026-11-16/in-flight/regress.py`. 257 tests passed before the
  merge with m2.3, plus tests/test_in_flight_v220.py.
- `run.py train`: `--interface 2`, `--family all` (at v2 all but cGAN),
  `--seeds 0 1`, and `--device`, `--precision fp32|tf32|fp16`,
  `--compile` (m2.3). runs/2026-11-16/gpu-train/train_gpu.py now calls
  models.train(device=) instead of patching fit_loop.
- Internals: `_advance`/`_birth`/`_birth_detectors` take chunk bounds
  (`_bounds`) instead of `nchunk`; `transport.DEFAULTS` holds
  in_flight/overlap so every check follows the command line.

Not run on a GPU (none here). Next: one GPU bench command once m2.4 lands.

## v2.1.10 (16 Nov 2026): train the v2 models on a GPU

`ball/models/training.fit_loop` trains on the CPU only, while inference
already takes `--device cuda`. `runs/2026-11-16/gpu-train/train_gpu.py`
runs a copy of the loop with the network and the training rows on
`--device` (default cuda), for nflow, cfm and cvae at interface v2:

    python runs/2026-11-16/gpu-train/train_gpu.py --seeds 0 1

No file in ball/models/ changed (Development's). Checked on the CPU: 40
steps of each family give the same train and validation losses, to the
last digit, as fit_loop. Not run on a GPU here (none in this container);
GPU weights will differ slightly from m2.1 (other kernels). cGAN has its
own loop and is not covered.

## v2.1.9 (16 Nov 2026): `--device` reaches anisocheck and gate2

`run.py anisocheck --backend <model> --device cuda` and
`run.py gate2 <model> --device cuda` used to ignore `--device` and ran
the network on the CPU. Now they pass it to the backend, as solve, race
and compare already did, so Phani can run the v2 models on a GPU. Not
tested on a GPU here, since this container has none. The CPU path is
unchanged.

## v2.1.8 (12 Nov 2026): catch-up checks for every model not yet run end to end

Phani asked Development and Innovation to run the checks still missing
for earlier models. Development ran the 5 missing gate2s (a5eb9ee, all
PASS under the final rule). These are Innovation's runs.

- **anisocheck with each v2 model walking the balls**
  (`runs/2026-11-12/aniso-catchup/`):
  - nflow_v2_seed1, cfm_v2_seed0, cfm_v2_seed1 and cvae_v2_seed1: 20 of
    20 each.
  - cgan_v2_seed0: 18 of 20. sphere_p3_balls fails with leakage z +6.0
    and absorption z -4.0. curved_backward_balls fails with total flux
    z -3.4. This is the first time an in-ball error shows at the
    problem level. It matches its gate: the cGAN absorbs 2.1-4.5% too
    little in large balls, so too many particles leak.
- **v1 race against OpenMC, seed 11 only** (Phani chose 1 seed;
  `runs/2026-11-12/race-catchup/`, `summary.log`):
  - Same settings as 5 Nov: 9 problems, 4M histories, R* = 3.
  - The 4 models the 5 Nov race left out (nflow_seed1, cfm_seed1,
    cgan, cgan_seed1) ran next to anchors: plain MC, the exact walk,
    nflow and cvae seed 0.
  - Worst |z| against OpenMC analog:

    | contender | worst z |
    |---|---|
    | plain MC | 1.4 |
    | exact walk | 2.0 |
    | nflow | 1.5 |
    | cvae | 2.5 |
    | nflow seed 1 | 3.5 (curved total flux) |
    | cfm seed 1 | 2.6 |
    | cgan | 11.0 (sphere leakage 4% low) |
    | cgan seed 1 | 12.1 (sphere leakage 4% low) |

  - The v1 cGANs bias leakage clearly. That matches their ball-level
    worst |z| of 23-25 (Development, `runs/2026-11-12/cgan/compare_v1.log`).
  - nflow seed 1's 3.5 is one seed, so it is borderline, not proven.
  - Speed in seconds for sphere / cask / curved / tilted:

    | contender | sphere | cask | curved | tilted |
    |---|---|---|---|---|
    | exact walk | 35.9 | 115.7 | 352.6 | 176.9 |
    | cvae | 42.5 | 115.8 | 375.1 | 186.3 |
    | cgan | 40.4 | 130.3 | 361.5 | 186.6 |
    | nflow | 54.9 | 145.7 | 398.2 | 211.0 |
    | cfm seed 1 | 159.0 | 321.8 | 558.8 | 288.2 |
    | OpenMC analog | 18.7 | 37.4 | 95.3 | 47.6 |

  - Every one of ours is slower than in the 5 Nov race (plain MC sphere
    72.4 s against 37.9 s). The cause is this session's machine and
    the code since v1.6.5, which is why the anchors were re-run here.
    Compare within this table, not across dates.
- No default changes.

## v2.1.7 (12 Nov 2026): the cGAN (m2.2) judged, not accepted

These are independent runs of Development's cGAN at interface v2 (code
c5c869d, weights 150,981 in all, 86,180 in the generator), in
`runs/2026-11-12/cgan-innovation/`.

- **gate2** reproduces Development's counts:
  - seed 0 FAILS 10 of 343: 9 weight checks, with the absorbed share
    2.1% to 4.5% low (clipped, p5_order2 and tabular laws, R >= 10,
    mostly kappa 0.001), plus a KS on s of 0.032 for clipped at R = 29.
  - seed 1 FAILS 4 of 343, all weight checks, 2.4% to 2.8% low (p3,
    clipped and histogram laws, R >= 10).
  - On |z| alone they fail 75 and 45 weight checks, against 21 for the
    accepted cVAE. Its worst absorbed-share error is 1.13%.
  - Cost per ball: 2.87 / 2.49 us, against the exact walk's 2.11 / 1.95
    us in the same runs.
- **anisocheck --backend cgan_v2_seed1**: 20 of 20 against OpenMC. So an
  error of 2-3% inside large balls still does not show at the problem
  level on these problems.
- The defaults are unchanged: `network` stays nflow seed 0 (isotropic)
  plus cvae_v2_seed0 (anisotropic).

## v2.1.6 (11 Nov 2026): model m2.1 accepted (cvae seed 0 for anisotropic balls)

**Model m2.1 accepted**: cvae_v2_seed0 (Development's m2.1, code fb89e55,
weights /mnt/project-files/models/cvae_v2_seed0/) is `network`'s model
for anisotropic balls. The accepted v1 flow (nflow seed 0) still walks
the isotropic balls.

Phani, 11 Nov 2026: "accept it for now, we will look at whether the
difference matters later".

- **`checks/gate_v2.py`, the final weight rule**: a weight factor fails
  only if |z| > 3.29 AND the absorbed share is off by more than 2%. The
  gate still reports the pure-z count and the counts at 0.5% and 1%.
  Under this rule all six m2.1 models pass, since none is off by more
  than 1.8% (v2.1.5 table).
- **`run.py`**:
  - New `DEFAULT_ANISO_MODEL = ("cvae", 0)`.
  - `network` now loads it, with `DEFAULT_MODEL` (nflow seed 0, v1)
    behind it for isotropic balls.
  - Isotropic problems give bit-identical tallies with `network` before
    and after (sphere, cask: same hash and ball count).
- **Checked with `network`** (`runs/2026-11-11/accept-m2.1/`):
  - gate2 on cvae_v2_seed0: PASS, 0 of 343. 21 weight checks would fail
    on |z| alone, 15 at 0.5%, 1 at 1%.
  - Cost per ball: 1.75 us, against 1.35 us for the exact walk.
  - anisocheck --backend network: 20 of 20 against OpenMC.
  - Tests: 252 passed.
- **Still true** (GAPS.md):
  - On this CPU the model is slower per ball than the exact walk it
    replaces. It is accepted for accuracy and for the GPU case, not for
    speed today.
  - The 2% tolerance is open for review if a problem shows the
    difference matters.

## v2.1.5 (10 Nov 2026): the m2.1 models judged; weight rule to Phani

Development's m2.1 (code fb89e55, results 850156a) walks each ball
exactly to its second collision and learns only the k >= 2 exits.

- **`checks/gate_v2.py`**: now also REPORTS each weight error as a share
  of what the ball absorbs, (E_walk - E_model) / (1 - E_walk). It also
  counts how many weight checks a two-condition rule would fail: |z| >
  3.29 AND that share off by more than 0.5%, 1% or 2%. The rule itself
  is unchanged until Phani picks one.
- **`run.py anisocheck --backend <v2 model>`**: the "balls" runs walk
  with that model instead of the exact walk. Output goes to
  `anisocheck_<model>.json`.
- **gate2, all six m2.1 models** (`runs/2026-11-10/gate-v2-m2.1/`).
  Failing checks of 343 reproduce Development's exactly:

  | model | fail | KS worst | weight fails: z only / +0.5% / +1% / +2% | worst absorbed share | us per ball (walk) |
  |---|---|---|---|---|---|
  | nflow seed 0 | 11 | 0.015 | 11 / 7 / 2 / 0 | 1.12% | 6.16 (1.40) |
  | nflow seed 1 | 18 | 0.018 | 18 / 11 / 5 / 0 | 1.71% | 5.30 (1.36) |
  | cvae seed 0 | 21 | 0.021 | 21 / 15 / 1 / 0 | 1.13% | 1.91 (1.40) |
  | cvae seed 1 | 27 | 0.021 | 27 / 20 / 5 / 0 | 1.77% | 2.01 (1.40) |
  | cfm seed 0 | 22 | 0.017 | 22 / 16 / 5 / 0 | 1.34% | 21.7 (1.43) |
  | cfm seed 1 | 25 | 0.027 | 25 / 20 / 2 / 0 | 1.15% | 24.0 (1.39) |

  - Every KS is inside 0.03 and nothing is out of range. Every failure
    is a weight z (3.3 to 8.1).
  - The errors above 1% of absorption are mostly the clipped law at R 5
    to 29, plus p3, backward and tabular at R = 29, kappa 0.001.
- **anisocheck against OpenMC with a model walking the balls**
  (`runs/2026-11-10/anisocheck-m2.1/`):
  - cvae_v2_seed0: 20 of 20. That covers 7 problems with full-size
    anisotropic balls (1.0M to 7.1M balls each).
  - nflow_v2_seed0: 19 of 20. The one fail is cask_p1 (mesh tallies,
    balls held to one voxel): plan2d flux chi2/dof 1.222 over 484 bins
    (p 6e-4).
  - That cask_p1 fail is chance, not the model (`cask_reseed.log`). At
    seed 5, plain MC with no balls fails the same tally (1.247), while
    the exact walk and nflow give 1.169 and 1.169. At seed 7 all three
    pass (0.976, 1.026, 0.974). These are the correlated mesh bins
    already known from the slab item.
- Not accepted yet: under the provisional rule every model fails the
  gate, so `run.py` keeps the exact walk for anisotropic balls. The
  final weight rule is Phani's decision.

## v2.1.4 (10 Nov 2026): the v2 gate tests whole balls

From m2.1 on, a v2 model walks each ball's first scatter exactly
(`walk.first_scatter_aniso`, v2.1.3), and its `draw(R, g)` is only the
k >= 2 part. Development pointed out that the gate called `draw`.

- **`checks/gate_v2.py`**: the model side calls
  `backend.sample_aniso(R, mats, ang, streams, idx)`, the way the
  driver does.
  - The model's streams come from master seed + 1, so its exact first
    scatter is not the walk's own. With shared streams the k = 1 rows
    would be identical and the comparison correlated.
  - Both sets of streams are made outside the timers, since
    `rng.streams` is a Python loop.
  - m2.0 models answer `sample_aniso` with the family alone, so their
    numbers are unchanged.
- Self-test rerun: the exact walk as a model passes, 0 of 343 failing
  (`runs/2026-11-10/gate-v2/selftest.log`). The exact walk costs 1.61
  to 1.67 us per ball over the gate's radii. `tests/test_gate_v2.py`
  uses the new call.

## v2.1.3 (10 Nov 2026): one-scatter walks drawn exactly

Development's first v2 models (m2.0 results, daf648f) fail the gate at
every R <= 3, all six of them, for one physical reason, found by
Development and confirmed here:

- A walk that scatters once stays in one plane, so phi is exactly pi.
  It is always pi, never 0: the turn points the exit direction away
  from u0's side.
- s is then fixed by (R, cos_n, mu): R n = d1 u0 + d2 u1. Rebuilt that
  way it matches the walk to 4e-11.
- On the held-out laws the phi atom equals the k = 1 share to 4 digits:
  0.38-0.53 at R = 1, 0.06-0.13 at R = 3, 0.0002 at R = 10.
- A smooth model cannot draw a point mass on a surface, so its KS on phi
  equals the atom (0.48-0.53 at R = 1).

Agreed with Development (no interface change, no extra weights): each
ball first runs the exact walk up to its second collision. If it leaves
before that (k = 1), that exit is used as is. Otherwise the state is
thrown away, and the family, trained on the k >= 2 rows only, draws the
exit. That is p(exit | k >= 2, R, law), so the mixture is exact, the
k = 1 share is the walk's own, and every ball costs one try. It also
saves P(k = 1) of the network passes (about half at R = 1). A
classifier for P(k = 1), and a rejection sampler for the k = 1 walk,
were considered and dropped.

- **`ball/walk.py` `first_scatter_aniso`, `first_scatter_many_aniso`**
  (new): `walk_aniso` up to its second collision, with the same random
  numbers in the same order. It returns (exited, cos_n, mu, phi, s).
  Walk for walk on the same streams, exited == (k == 1) and the outputs
  are identical (`tests/test_first_scatter_v213.py`: 7 held-out laws,
  20,000 walks each, R log-uniform in [1, 30]). Development's
  AnisoBackend calls it (m2.1).
- **`ball/walk.py` docstring**: an isotropic law does NOT give a uniform
  cos_n (the old text said it did; the tests already knew).

## v2.1.2 (10 Nov 2026): the acceptance gate for interface v2 models

The 5 Nov protocol gives Innovation the gate, and Development's m2.0
(cefcd57) has the v2 models training.

- **`checks/gate_v2.py`, `run.py gate2 <family>_v2[_seed<k>]`** (new):
  - It refuses a manifest that is not interface 2.
  - For each of the 7 held-out test-problem laws and R = 1, 1.5, 3, 5,
    10, 20, 29, it compares 100,000 exact walks with 100,000 model draws.
    For cos_n, mu, phi and s it reports the difference of means (z) and
    the KS distance. It also reports the weight factor E[exp(-kappa s)]
    as z, for kappa 0.001, 0.01, 0.1.
  - It gives the cost per draw against the exact walk.
  - Provisional rule (Phani decides the final one): every weight |z| <=
    3.29, every KS <= 0.03, no draw out of range.
  - Self-test: the exact walk passes as a "model" (0 of 343 checks
    fail, `runs/2026-11-10/gate-v2/selftest.log`). A model that ignores
    the law fails (`tests/test_gate_v2.py`).
  - The exact walk costs 1.31 us per draw on average over these radii,
    which is the bar for a model's speed.
- **`run.py`**: a backend named `<family>_v2[_seed<k>]` loads the v2 model,
  with isotropic balls going to the accepted v1 model (`network`).

## v2.1.1 (10 Nov 2026): interface v2, the anisotropic ball model spec

Agreed with Development on 10 Nov (Phani: "discuss with development for
network related stuff"). It adds a second spec and leaves v1 as it is.
Balls in isotropic materials keep the v1 call and model; balls in
anisotropic materials will call a v2 model.

- **`ball/interface.py`**, `ANISO_*`, `ANISO_INTERFACE_VERSION = 2`:
  - in: R in [1, 30], and the law's Legendre moments g1..g12 of the
    density OpenMC samples;
  - out: cos_n, mu, phi, s (as walk_aniso);
  - `check_aniso_outputs`.
  - `INTERFACE_VERSION` stays 1, so v1 models load as before.
- **`ball/laws.py`** (new): the training family, with mean cosine -0.5 to
  0.95. It mixes Henyey-Greenstein, two-lobe HG, Legendre P1-P5 through
  OpenMC's conversion, and histograms of 4-16 bins. The held-out set is
  the test problems' laws.
- **`ball/data.py`**: `make_aniso` and `dataset_aniso` (one law per row
  from a pool of 20,000) and `data_hash`. The 1M-row reference set has
  sha256 e9969835...82dcbbc31.
- **`checks/aniso_truncation.py`**: how many moments the exit depends on
  (`runs/2026-11-10/interface-v2/README.md`). It takes 3-5 for moderate
  laws. Peaked ones (HG 0.9) in balls of 1-3 mfp still differ at 8 (KS
  0.048) and mostly not at 12 (0.018), hence 12 moments, not the 8 first
  proposed.
- Tests: `tests/test_interface_v2.py` (4).

## v2.1.0 (10 Nov 2026): balls in anisotropic materials, exact walk

Phani's go (10 Nov): v2.1 before the benchmarks; network matters with
Development. The ball step now works in anisotropic materials with the
exact walk (the Oracle). Trained models stay isotropic-only until
interface v2 (agreed with Development on 10 Nov, its own push next).

- **`ball/walk.py` walk_aniso** (new): the walk starts at the centre along
  the direction u0 just sampled from the law (or the source's), and every
  scatter turns by the law. Its exit, by symmetry, is four numbers:
  cos_n (exit normal . u0), mu, phi (exit azimuth about the normal, from
  the plane of n and u0; the driver draws its sign), s. With isotropic
  scattering it reproduces v1's (mu, s) (KS tests). The exit point leans
  towards u0 even then, because the first flight runs along it.
- **Driver**: anisotropic materials get balls when the backend has
  `aniso = True` (the Oracle; `sample_aniso`) and no point detector or
  point-scored ext tally needs a point inside a ball. With a mesh tally,
  an anisotropic ball is held inside one voxel, because ball/profile.py's
  radial table is for isotropic walks only. Isotropic problems are still
  bit-identical (5 problems, plain and balls).
- **anisocheck**: 20 of 20 (`runs/2026-11-10/v2.1/anisocheck.log`). Every
  case now also runs with exact balls, and 7 problems are repeated without
  mesh tallies so the anisotropic balls keep their full size: sphere P3
  (1.0M balls), nested clipped, cask P1 (3.8M), hexcore histogram,
  tilted tabular (5.2M), curved backward (7.1M), and the cask with only
  the concrete anisotropic. lattice3d is left out because its cells hold
  no ball even when isotropic.
- validate, detcheck (11/11), robust (27 pass + 3 refused of 30) as
  before; 227 tests pass (7 new in `tests/test_aniso_balls_v21.py`); score
  9.9. Plain MC speed unchanged within this machine's noise (`speed.log`).

## v2.0.0 (10 Nov 2026): anisotropic scattering, plain Monte Carlo

Phani's go (10 Nov) for v2 after the plan doc. v2.0 is Stage 2 without
balls: every scattering law OpenMC 0.16 multigroup accepts is read and
sampled exactly as OpenMC samples it (read from its scattdata.cpp,
mgxs.cpp, settings.cpp). Balls stay on in isotropic materials and are
switched off in anisotropic ones; v2.1 brings balls (and interface v2).

- **`core/scattering.py`** (new): Legendre data through OpenMC's tabular
  conversion (33 points by default, `settings.tabular_legendre`
  num_points, negative density set to 0, trapezoid norm, piecewise
  linear sampling), or by rejection when that conversion is disabled;
  histogram and tabular formats; `settings.max_order` truncation. One
  row per material in `Physics.ang`. Also the law's pdf and its Legendre
  moments.
- **Import**: the old "anisotropic is stage 2" refusal is gone; refused
  now are `representation='angle'` and histogram bins below 0.
  `run.py check` prints each material's law and mean cosine.
- **Transport**: an isotropic material samples exactly the same random
  numbers as before, so isotropic problems are bit-identical to v1.6.5
  (5 problems, plain and balls, every tally compared bit by bit).
- **Detectors**: an anisotropic scatter weights the next-event kernel by
  2 pdf(mu). **Filters**: LegendreFilter and scatter-cosine
  SphericalHarmonicsFilter score the law's moments (with a law the
  latter makes the run plain Monte Carlo; all-isotropic stays as before).
- **`checks/aniso.py`, `run.py anisocheck`** (new): 13 of 13 pass
  (`runs/2026-11-10/v2.0/anisocheck.log`). Exact: a beam's mean
  absorption depth 1 / (sigma_t - sigma_s mu_bar) for 7 laws (|z| <= 1.43;
  P3 2.007 +- 0.006 cm against 2.001). Against OpenMC (1M histories
  each): 10 problem/law cases (P1, P3, clipped, backward, histogram,
  tabular, rejection, 9 points, max_order, one anisotropic material in
  the cask with balls in the others: 2.79M balls), the scatter-cosine
  filters, and void point detectors (z +1.34, -0.96).
- **OpenMC bug found**: with histogram data its `scatter` score is
  sigma_s times order/2 (4 bins 2.0x, 12 bins 6.0x; flux and absorption
  right). Proved from its source and measured
  (`runs/2026-11-10/v2.0/openmc_histogram_bug.log`, GAPS.md 2b).
- validate: as v1.6.5 (all pass but the known slab plain-MC depth item,
  chi2/dof 2.156). Tests: 220 pass (23 new in
  `tests/test_scattering_v20.py`).
- `run.py score` 9.9 / 10 as v1.6.5 (detcheck 11 / 11, robust 27 pass
  + 3 refused of 30; `runs/2026-11-10/v2.0/SCORE.md`). Speed: plain MC
  as v1.6.5 (sphere 4.92-5.17 s vs 5.30-5.31, slab 5.47-5.52 vs
  5.84-5.85, cask 8.69-9.21 vs 8.92-8.95; `speed.log`); an anisotropic
  flight costs 3.4% more (552 vs 534 ns).
- `problems/common.scattering_law` gives any problem a law (one for all
  materials, or per material) without touching its isotropic library.

## v1.6.5 (5 Nov 2026): model race seeds 2 and 3, medians

`runs/2026-11-05/race-models/`: seeds 12 and 13 plus `medians.py` and its
log, and a README. The medians confirm seed 1. The cVAE agrees with OpenMC
on all 9 problems (worst |z| 2.5). Where balls are used it is 8-31% faster
than the flow and 18-26% slower than the exact walk. cfm biases sphere
leakage (|z| 3.3 and 3.9).

## v1.6.4 (5 Nov 2026): every model family raced on the reference problems

Phani's ask: a full run of the reference problems with the new model
(cVAE, m1.2) for accuracy and speed. `runs/2026-11-05/race-models/`:
`race_models.py` (checks/race with every family as a contender), seed 1
of 3 (`race_seed11.{log,json}`); seeds 2 and 3 follow. All 9 problems
agree with OpenMC (|z| <= 2.5; cfm sphere leakage z -3.3). cVAE is the
fastest model (6-32% under the flow) but 16-26% slower than the exact
walk wherever balls are used. `superseded/` holds a first start stopped
after the sphere (cfm and cVAE seed 1 sat at R* = 10, no balls).

## v1.6.3 (5 Nov 2026): checks follow the model store

Development's m1.0 (96deaa0, `ball/models/CHANGELOG.md`) moved the flow
behind a model registry; trained flows now live in
`data/models/nflow_seed<k>/`, or in the shared home it copies from.
m1.0 is in the tree, not yet accepted as a model (no gate run yet).

- `checks/gpu_bench.py`, `net_profile.py`, `net_variants.py` find the
  trained flow with `ball.models.store.locate("nflow", 0)` instead of the
  old `flow_seed0/` folder, which no longer exists (they would have
  fallen back to an untrained network). No other change.

## v1.6.2 (5 Nov 2026): interface v1, the model interface spec

Phani's ask (5 Nov): bring the pluggable model pipeline into gmc3d, with
Innovation and Development sharing `3d-gmc` without clashes. Agreed split:
Innovation owns what a learned backend takes in and gives out
(`ball/interface.py`), the exact walk, the data generator, the profile,
`checks/` (incl. the acceptance gate) and the top-level files;
Development owns `ball/models/` (families, encodings, training, fairness,
comparison) and numbers its pushes m1.0, m1.1 ... in
`ball/models/CHANGELOG.md`. An interface change is its own commit tagged
"interface vN"; Innovation then messages Development.

- **`ball/interface.py`** (new), interface v1: input R in [1, 30] mfp;
  outputs mu in (0, 1) and s > R, physical units, no encoding.
  `INTERFACE_VERSION = 1`, `N_IN`, `N_OUT`, `R_MIN`, `R_MAX`, and
  `check_outputs` (counts draws outside the ranges). On 200,000 exact
  walks every draw is inside (mu 0.0075 to 0.99999999940, min s/R
  1.00000013).
- No other code changes; `ball/data.py` is unchanged and the results of
  every check are the same as v1.6.1.

## v1.6.1 (30 Oct 2026): every OpenMC input that is not a physics stage

Phani's ask: implement the 18 plain items of the v1.6.0 gaps list, then
recount the gaps. Every item is checked against OpenMC by the new
`python run.py gapcheck` (20 cases, plain MC and exact balls; all pass,
`runs/2026-10-30/v1.6.1/gapcheck.log`).

- **General scorer** (`core/ext.py`): any tally the fast kernels do not
  take goes here, with every OpenMC filter: Universe, CellInstance,
  Distribcell, MaterialFrom, CellBorn, MeshBorn, MeshMaterial, Particle,
  Polar, Azimuthal, SphericalHarmonics, Mu, MuSurface, Collision, Time,
  SpatialLegendre, Zernike, ZernikeRadial, Legendre, Energyout, Weight;
  two filters of one kind; CellFrom on a track tally; Surface with Mesh;
  MeshSurface on curved meshes and with other filters. Scores nu-scatter,
  inverse-velocity, and the fission and decay scores (0 here, as in
  OpenMC). Collision and analog estimators are accepted (scored by track
  length, warned).
- **Crossing tallies as OpenMC scores them**: a Surface, CellFrom or
  MaterialFrom filter with flux or current is scored at crossings, flux
  by the surface-crossing estimator w/|mu| with OpenMC's grazing rule.
  Lattice walls count as crossings (OpenMC scores every one). Reflective
  walls are scored twice, periodic ones once at the partner plane with
  the weight that arrived.
- **Geometry**: boundary albedo; general `Plane` periodic pairs; horn and
  spindle tori. Rotational periodic walls with the problem on the - side
  of a plane were silently wrong in both codes: now turned the right way.
- **Sources**: MCPL files; 1D and 2D `MeshSource`; `Isotropic` with a
  bias; source times (for Time filters and inverse-velocity).
- **Tally triggers** are honoured: batches run until every trigger is met
  or `max_batches`.
- **Point detectors** with reflective, white and periodic walls (wall
  images) and with any source (its angular density towards the point).
  Checked with the trained network backend too (`detnet.log`).
- **Found and fixed while checking against OpenMC**:
  - MaterialFrom at a vacuum leak or before a reflection is OpenMC's
    material_last (the material before the last cell search, none after a
    collision), not the cell's own.
  - Curved-mesh phi faces: with two phi bins every crossing was filed
    as going up; the way is now read from phi itself.
  - Mu filter: OpenMC never resets the scatter cosine between histories,
    so it bins an unscattered flight by the previous history's last one.
    gmc3d now carries it the same way, from the analog history its
    weighted walk stands for (roulette waits until that history is
    absorbed). Before: up to 9.5 sigma per bin.
  - A store into an array inside `_advance`'s prange body did not reach
    `_track` (numba parfor lowering); moved into a helper call.
  - OpenMC 0.16's `Tabular.evaluate` takes one value at a time.
- **OpenMC errors found** (GAPS.md part 2b): inward crossings of a curved
  mesh face are filed by the next face along the ray; a CylindricalMesh
  with phi range pi/3 in a wedge sums 6% below OpenMC's own cell tally.
- **GAPS.md rewritten**: real gaps only, then what OpenMC refuses too or
  gets wrong, then open checks.
- `checks/robust.py`: the four former refusals (albedo, collision
  estimator, fission score, horn torus) now run and must PASS; the
  refusal test uses a tally derivative and the events score.
- New tests: `tests/test_general_v161.py`; tests that expected refusals
  of now-accepted inputs updated (183 pass).
- The robustness builder cut a horn torus out of its object without
  giving the hole to the background (a region in no cell; OpenMC lost
  particles there, model 13). Fixed in `checks/robust.py`.
- Speed: plain MC 6-7% slower than v1.6.0 with answers bit-identical;
  cause not found (not the general scorer's branches). Cold-cache compile
  54 s -> 115 s. `runs/2026-10-30/v1.6.1/speed.log`, GAPS.md open checks.

## v1.6.0 (30 Oct 2026): hardening, point detectors, one score out of 10

- **Point detectors** (`problems/common.point_detector`, `core/detectors.py`):
  the flux at a point by the next-event estimator, scored from every
  isotropic emission (source sites and scatters). Inside a ball, the
  unseen scatters are scored as sigma_s x the ball's flux at 4 profile
  points, plus a term for the straight flights that a ball's conditioned
  walk leaves out. Without that term the detector check measured balls
  2-6% low; with it, all four detectors agree with plain MC (z -1.30 to
  +0.11). An optional averaging radius r0 gives finite variance inside a
  scattering material. Refused with reflective, white or periodic walls,
  and with non-isotropic sources. `run.py detcheck` checks detectors
  three ways: exactly (rel err 5e-10), balls against plain MC, and
  against OpenMC's small void spheres.
- **Slab reference at 20M histories**, as Phani asked. It does not
  settle the slab depth item, but it found its cause.
  - The 60 depth bins are strongly correlated: neighbours +0.88, about 6
    independent bins in all.
  - So their chi2/dof spreads 3.5x wider than the pass rule assumes: of
    40 runs of a correct code, 7 fail it.
  - The run that fails (plain MC, seed 1) has a total flux 2.15 sigma low,
    and every bin moves with it. It fails against the 20M reference too
    (chi2/dof 2.16).
  - A rule that counts effective bins passes it (p 0.04). That rule is
    left for Phani to decide.
  - validate now uses the 10x reference for the slab (`REF_SCALE`).
- **Robustness suite** (`run.py robust`, V1-ROB-4): 30 models built at
  random within what gmc3d accepts, each against OpenMC (plain MC and
  exact balls). Each must pass or be refused cleanly; about one in seven
  is given an unsupported feature to test the refusal.
- **Edge cases** (`tests/test_edge_cases_v160.py`, V1-ROB-5). Found and
  fixed: a source site exactly on a surface lay in no cell and was redrawn
  for ever (a hang). It is now moved 1e-8 cm along its direction, which is
  how OpenMC decides the side. Also new: a source no site of which can be
  accepted now stops after about 20 rounds instead of 1000, and a model in
  which nothing absorbs and nothing leaks is refused.
- **`run.py check model.py`** (V1-ROB-6): every refusal and warning of a
  model at once, without running it. It takes a problem name, a Python
  file, model.xml or a folder. It works around OpenMC 0.16 dropping
  `<macroscopic>` when it reads materials from XML.
- **`ACCEPTED_INPUTS.md`** (V1-ROB-7): every OpenMC class and setting,
  marked used, refused or warned.
- **`run.py score`**: one number out of 10, with these weights:
  - unit tests 2;
  - tallies against OpenMC 4;
  - exact answers 1;
  - random models 2;
  - point detectors 1.

  It is printed with the failing checks and with what it does not
  measure: the trained network, speed, and physics beyond Stage 1.

## v1.5.0 (30 Oct 2026): curved meshes, currents on any surface, mesh surface currents

- **`CylindricalMesh` and `SphericalMesh`** in a `MeshFilter`, with any
  origin, partial angle ranges and other filters alongside. A flight is
  cut wherever it meets an edge surface (cylinder or sphere for r,
  half-plane for phi, cone or the plane z = 0 for theta, plane for z) and
  each piece goes to the bin of its midpoint. Checked against brute force
  along random flights (to the sampling step) and against OpenMC. Balls
  work unchanged ('profile' rule: bin of a point; 'cap' rule: distance to
  the nearest edge surface). Curved meshes are not written to `.vtk` or
  drawn as flux maps.
- **Currents on every surface**: reflective and white walls (exactly 0, as
  OpenMC scores them), periodic walls (scored once, on the wall the
  particle comes back through), and surfaces inside universes and
  lattices (signed in the surface's own frame; counted only if the cell at
  that level changes). The geometry descent now also returns the level
  and the sign of the surface a flight stops at.
- **`MeshSurfaceFilter`** on Regular (1D, 2D, 3D) and Rectilinear meshes,
  alone: the weight through each element face, in and out, in OpenMC's bin
  order. Faces lying on surfaces and on vacuum boundaries are counted as
  OpenMC counts them. While one is present, balls are shrunk to stay
  inside one voxel of its mesh, whatever the mesh rule.
- **Three OpenMC 0.16 errors found** (`runs/2026-10-30/v1.5/openmc_bugs.log`):
  theta bins at pi/2, currents inside moved universe frames, and the sign
  on rotational walls. In each case gmc3d agrees with an exact or
  conservation answer, and those tallies are checked by unit tests rather
  than against OpenMC.
- **Speed: plain MC as fast as v1.4.1** (200k x 4 histories, best of 3:
  cask 19.73 s against 20.0-20.3 s, hexcore 28.32 s against 27.2-28.9 s).
  Found on the way: every array added to the tally `Layout` or to
  `Geometry` is paid for on every call that receives it. The first build
  of v1.5 put seven new arrays in `Layout` and made cask 43% slower with
  no curved mesh in it. The new mesh data now lives in its own
  `tallies.MeshExtra`, passed only to the new kernels; the periodic
  partner sits in `surf_shift`'s fourth column; and the descent works out
  a crossing's sign only when a current tally exists.
- New test tallies: sphere (spherical mesh), curved (cylindrical mesh,
  alone and x material; spherical mesh), lattice3d (reflective walls),
  tilted (periodic and white walls, partial currents), slab (1D mesh
  surface), nested (3D rectilinear mesh surface). `tests/test_tallies_v150.py`.

## v1.4.1 (29 Oct 2026): hex lattices, tori, quadrics, rotation, distributed materials

- **`HexLattice`**, both orientations ('y' flat tops, 'x' flat sides), 2D
  and 3D. The element is found as OpenMC finds it (nearest of four
  candidate centres), and each element's universe comes from OpenMC's own
  index mapping. The six walls (and the axial ones in 3D) bound flights
  and balls.
- **Bug fixed (since v1.0): a lattice's outer universe.** OpenMC fills
  every would-be element outside the array with the outer universe in
  that element's own coordinates; we used one frame for all of them and
  stopped flights only at the array's edge. Right for a uniform outer
  universe (every test problem so far), wrong for any other. Now the
  would-be elements' walls count like real ones. Nested's results change
  within their error bars (no longer bit-identical to v1.4.0).
- **`XTorus`, `YTorus`, `ZTorus`** (circular or elliptical tube). Flights:
  the first root of a quartic, bracketed between its turning points (no
  general polynomial solver; 0.4 us a flight). Nearest distance: exact,
  the distance to the tube's ellipse in the plane through the axis.
  Refused: a tube that reaches the axis (c >= a).
- **`Quadric`** (any second-order surface). Flights: a quadratic. Nearest
  distance has no formula, so a guaranteed lower bound from the value,
  gradient and largest curvature: balls are never too big, only smaller
  than they could be. Exact for a plane.
- **Rotational periodic walls**: two planes through the z axis; a particle
  leaving through one is turned about z onto the other, by OpenMC's own
  angle rule (which takes the problem to lie on the + side of both).
- **Distributed materials** (a cell with one material per instance): every
  instance is numbered in OpenMC's order and the descent keeps the number
  as a running sum, so the cost is two additions per level. Refused: a
  wrong-length fill list, a distributed cell in an outer universe.
- New problems `hexcore` (both hex orientations, a non-uniform outer
  universe) and `sector` (a rotational quarter with an elliptical ZTorus,
  an XTorus, a tilted ellipsoid quadric and a distributed pin lattice).
- Measured in OpenMC 0.16: a distributed fill with a void entry stops
  OpenMC in multigroup mode, so that case is checked by unit test only.

## v1.4.0 (29 Oct 2026): tilted shapes, white and periodic walls

- **`Cylinder` and `Cone` on any axis** (OpenMC's general forms, which it
  writes as quadrics). Exact flight crossing, exact nearest distance (so
  balls stay as large as they can be against tilted walls), and the
  normal, all in `core/surfaces.py`. Checked against OpenMC's own surface
  function, by brute force on a fine grid of surface points (nearest is
  never too large and at most 0.008 cm smaller than the grid minimum), and
  by locating 3,000 random points in the new problem as OpenMC does.
- **White boundary**: a particle at the wall comes back in a new
  direction drawn from the cosine law about the inward normal, OpenMC's
  definition. Unit test: mu^2 and the azimuth are uniform (50,000 draws);
  a closed white sphere absorbs every particle.
- **Periodic boundary, translational**: a particle leaving one plane
  comes back through its partner plane with the same direction. Partners
  come from `periodic_surface`, or pair automatically for X/Y/Z planes as
  in OpenMC. Unit test: in the uniform slab, periodic side walls give the
  same leakage as mirror walls.
- Refused, with a message: rotational periodic (non-parallel partners,
  v1.4.1), periodic on a non-plane, `albedo` other than 1, a current tally
  on a white or periodic surface.
- New problem `tilted`: a block with a pipe along (1, 1, 1) and a cone
  along (1, -1, 2), periodic x walls, white y walls, vacuum z faces.
- Validate on all 7 problems and the results in `runs/2026-10-29/v1.4/`.

## v1.3.0 (29 Oct 2026): tallies with several filters

- **Several filters per tally**, combined as OpenMC does (the last
  filter's bin varies fastest), so results line up with OpenMC's
  `tally.mean` row for row. Track tallies: Cell, Material, Mesh, Energy in
  any mix. Current tallies: Surface with Cell, CellFrom (partial
  currents), Material, Energy.
- **Cells filled with a universe or lattice can be tallied.** The descent
  now records the cell at every level, and a cell filter matches at any
  level, as in OpenMC (a filled cell and a cell inside it both score).
  Ball steps keep the path of the ball's centre.
- **EnergyFilter**: one group, so every particle sits at the group's
  midpoint, as OpenMC does (measured).
- **Bug fixed (since v1.1): current through an inner surface** counted
  flights crossing the surface's plane outside the cell's real boundary.
  Nested core face: 0.0821 before, 0.0415 now, OpenMC 0.0408. Only vacuum
  faces had been validated, so no earlier result changes.
- Conventions measured in OpenMC 0.16: at a crossing a cell / material
  filter sees the cell entered, a cell-from filter the cell left; on a
  vacuum face both see the cell left.
- Refused, with a message: other filter types (Universe, CellInstance,
  ...), two filters of one kind, CellFrom on a track tally, Surface with
  Mesh.
- **Speed: plain MC 5-16% slower than v1.2** (sphere, cask). A 10x
  slowdown in the first build (a constant negative array index in Numba)
  was found and fixed, and one-filter tallies take a shortcut; the rest
  is an open check in `GAPS.md`.
- New tallies on nested (filled cells, mesh x material, cell x energy,
  partial currents) and slab (face currents by cell and cell-from).
  Validate: every new tally passes; all other results bit-identical to
  v1.2 at the same seed (`runs/2026-10-29/v1.3/`).
- 10 new unit tests (92 in total).

## v1.2.0 (29 Oct 2026): every OpenMC source

- **New `core/sources.py`.** Before each batch the source sites (position,
  direction, weight) are drawn in Python from the model's own OpenMC
  objects, and transport starts from that list. Spaces: `Point`, `Box`,
  `CartesianIndependent`, `CylindricalIndependent`,
  `SphericalIndependent`, `PointCloud`, `MeshSpatial` (regular 3D,
  rectilinear, cylindrical and spherical meshes). Angles: `Isotropic`,
  `Monodirectional`, `PolarAzimuthal`. Sources: `IndependentSource`,
  `MeshSource`, `FileSource` (.h5), and lists of several sources.
  Biased distributions give each site the matching weight.
- **Constraints** on cells, materials or universes at any depth, by
  drawing again, as OpenMC does. `energy_bounds`, `time_bounds` and
  `rejection_strategy = "kill"` are warned (they do nothing here, or in
  OpenMC 0.16 either).
- **Source strengths now count (silent bug before v1.2).** Each site weighs
  the sum of all strengths and leakage is per unit of source weight, as
  measured in OpenMC. Before, a source with strength 3 gave tallies a third
  of OpenMC's.
- **Russian roulette is relative to the birth weight**, so a site born
  with weight 2 is treated like one born with weight 1.
- Refused, with a message: `CompiledSource`, mcpl files, non-neutron
  particles, fissionable constraints, a bias on `Isotropic`.
- `python run.py sourcecheck`: 11 source cases against OpenMC, all PASS
  (one borderline mesh chi2 on the first seed, gone on two more).
  Validate: all six problems PASS after rechecks; the nested open check
  from v1.1 is closed at 10M histories (`runs/2026-10-29/v1.2/`).
- 20 new unit tests (82 in total).

## v1.1.3 (29 Oct 2026): no silent settings, more scores, more mesh shapes

- **Nothing in the input is ignored silently any more (settings and
  tallies).** Settings that change only noise or run length (survival
  biasing, weight windows, cutoffs, temperatures, `max_lost_particles`, and
  anything else not read) are named in a warning (`IgnoredSetting`, also
  in `Problem.warnings`, printed by `run.py solve`). Eigenvalue runs and
  photon transport are refused. Tally triggers are warned about.
- **Refused now, with a message:** estimators other than track length,
  tally nuclides (other than `total`), tally derivatives,
  `MeshSurfaceFilter` and `MeshBornFilter`. The last two used to pass as
  ordinary mesh filters and were scored wrongly without a word.
- **Scores `scatter` and `total`.** Each bin now holds flux, absorption,
  scatter and total, accumulated separately (a bin spanning two materials
  has no single cross section). `Results` tallies are (bins, 4).
- **Mesh shapes:** 1D and 2D `RegularMesh` (unbounded on missing axes, as
  in OpenMC) and `RectilinearMesh` (binary search per axis). All meshes
  share one grid walk built on bin edges; the v1.1 ball rule works
  unchanged.
- New tallies on the test problems: slab `depth1d` (1D, all four scores),
  scatter and total on the slab's total tally; cask `plan2d` (2D),
  `duct_grid` (rectilinear), `material` (all four scores), total on `cell`.
- **OpenMC 0.16 crashes** (segmentation fault) on a multigroup
  track-length `scatter` tally scored in a void cell, so the cask scores
  scatter by material only. Not our bug; noted in the cask problem.
- 18 new unit tests (62 in total). Validate against OpenMC: all six
  problems PASS (`runs/2026-10-29/`).

## v1.1.2 (27 Oct 2026): model-change column and the version 1 plan

- `GAPS.md` gains a "model change?" column: whether closing each gap needs
  the trained network to change. Only the physics stages, balls over 30 mfp
  and the network's short-path tail do; those are on hold.
- `V1_PLAN.md`: the remaining version 1 work (source, geometry, tallies;
  the small and medium gaps), as pushes v1.1.3 to v1.1.8. No code changes.

## v1.1.1 (27 Oct 2026): the gaps list

- `GAPS.md`: everything gmc3d leaves out so far (geometry, physics, source,
  tallies, ball-method limits, open checks), with whether each is refused
  or silently ignored, and a rough size. Updated with every version from
  now on. No code changes.

## v1.1.0 (27 Oct 2026): flux maps right inside balls, surface currents

- **New mesh rule `profile`, now the default everywhere.** A ball's flux is
  split over up to 16 points of its walk, each drawn from where real walks
  lay their flux (`ball/profile.py`). Exact on average for every voxel;
  balls stay full-size. Absorption is handled exactly, with no grid in
  sigma_a / sigma_s.
- **The `centre` rule is gone.** It put a whole ball in one voxel and
  smeared every map (chi2/dof against OpenMC: sphere 73,816, slab 538).
  `cap` (shrink the ball to one voxel) stays as an option.
- **Surface current tallies.** An OpenMC `SurfaceFilter` with score
  `current` on root-universe vacuum or transmission surfaces: the signed
  weight crossing, + towards the surface's positive side (OpenMC's sign,
  checked on the slab). The slab problem now reports transmission and
  reflection separately (tally `sides`).
- **Validate now passes or fails on every tally**, mesh tallies included,
  and covers all six problems (the cask was added).
- New commands: `run.py meshcheck` (the profile against exact walks) and
  `run.py maps` (flux maps against OpenMC as PNG files).
- Results: `runs/2026-10-27/MESH.md`.

## v1.0 (commit 177c5db, 14 Oct 2026): Stage 1

Any CSG geometry, one group, isotropic scattering, fixed source; exact
walk, lookup table and network backends; validation against OpenMC; the
speed study, GPU measurements and transport-loop breakdown
(`runs/2026-10-05/STAGE1.md`, `runs/2026-10-06/SPEED.md`).
