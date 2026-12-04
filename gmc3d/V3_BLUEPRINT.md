# gmc3d v3 blueprint: multigroup energy and mixtures

Approved by Phani on 3 Dec 2026, from the Stage 3 master plan
(https://claude.ai/artifact/8bCAGrRCDC4JEy1bbLuHzt). Code base: the repo
as it stands at v2.2.4 (one energy group, balls working, models m2.1
accepted). The work is done in **local git only** (section 0.2): nothing is
pushed to GitHub.

This file is written so that **any engineer or AI model can build v3 from it
alone**. It says what to build, where in the code, which invariants must hold,
and which tests decide "done". When this file and the code disagree, trust the
code, then fix this file.

---

## 0. Read this first

### 0.1 What gmc3d is

gmc3d runs OpenMC multigroup fixed-source models with its own Monte Carlo
transport (Numba, CPU) and an optional **ball step**. A ball is the largest
sphere around a neutron that holds one material. Instead of tracking every
collision inside it, the code draws where the neutron leaves the ball from the
exact random walk (`ball/oracle.py`) or a trained generative model
(`ball/models/`). Everything is checked against OpenMC 0.16 in multigroup mode
on the same library.

Today, at v2.2.x:

- one energy group;
- isotropic and every OpenMC anisotropic scattering format;
- materials must be one `add_macroscopic` entry (nuclides are refused).

### 0.2 Rules of the repository (never break these)

1. **Local git only.** Before any change, check the working tree is clean
   (`git status`) and that `gmc3d/VERSION` reads `2.2.6` (the version that
   carries this file; the code is unchanged since 2.2.4), then create a new
   local branch from where you are and work only on it:

   ```
   git status                      # must be clean; stop and ask if not
   cat gmc3d/VERSION               # must read 2.2.6
   git switch -c v3-multigroup     # new local branch
   ```

   Commit on `v3-multigroup` as you go. Never `git push`, never add or change
   a remote, never commit to `main` or `3d-gmc`, never rewrite history
   (`rebase`, `commit --amend`, `reset --hard`) on commits already made.
   Phani decides later how this branch reaches GitHub.
2. **Every version commit carries a version:** `gmc3d/VERSION`, a `gmc3d/CHANGELOG.md`
   entry, and an updated `gmc3d/GAPS.md` (what this version still refuses or
   ignores). v3.0 is `3.0.0`; fixes inside it are `3.0.1`, etc.
3. Ownership: `ball/models/` belongs to the Development track. Everything else
   (`core/`, `problems/`, `ball/walk.py`, `ball/interface.py`, `ball/data.py`,
   `checks/`, `run.py`, docs) belongs to the Innovation track.
4. Nothing substantial is built without Phani's approval. This blueprint is
   approved; new scope is not.
5. Every report gives what was run, the raw numbers, the diagnosis, and what
   stopped it there. Speed is quoted only from the same session, median of 3
   seeds, with the OpenMC mode named.
6. Never commit model weights (`models/` is gitignored; keep them outside
   git, e.g. under `data/models/`).

### 0.3 Environment

- Python with Numba, NumPy, SciPy, PyTorch (CPU), and **OpenMC 0.16.0**. In
  the cloud container they live in a micromamba env at
  `/opt/mm/root/envs/gmc`; elsewhere `pip install openmc==0.16.0` is not
  available, so use conda-forge.
- Run everything from `gmc3d/`: `python run.py <command>`.
- Tests: `python -m pytest tests -q` (about 200 tests).
- **Numba cache gotcha:** `@njit(cache=True)` keeps stale compiled callees
  across modules. After editing any `core/*.py` kernel, delete the cache
  (`find . -name '*.nbi' -o -name '*.nbc' | xargs rm -f`) before timing or
  regression runs.
- **Kernel-tuple gotcha (measured 2 Nov 2026):** every array added to a
  namedtuple that the kernels receive (`Physics`, `Layout`, `Geometry`) slows
  every flight. Put new arrays in a **separate small namedtuple** and time
  `slab` before and after.
- `pkill -f <pattern>` inside a shell call can kill that shell itself.

### 0.4 Physics conventions you must keep

- Flights are sampled at the **scatter** rate: `d = -log(1-xi) / sigma_s`
  (`core/transport.py:523`). Absorption is a continuous weight
  `wgt *= exp(-sigma_a * step)` (`core/transport.py:598`). This is an
  implicit-capture estimator; it is unbiased.
- So a ball's radius in mean free paths is **R = radius_cm x sigma_s**
  (`core/transport.py:542`), and its absorption weight is
  `exp(-(sigma_a / sigma_s) * s)` with s in those mean free paths.
  **Do not switch to sigma_t.** (The 18 Nov plan said sigma_t; that was wrong.)
- Isotropic scattering consumes random numbers exactly as before v2, so old
  problems stay bit-identical. Any new random draw must be gated so that a
  one-group run draws nothing new.

---

## 1. Stage 3 at a glance

| Version | Delivers | Owner |
| --- | --- | --- |
| **v3.0** | G-group plain Monte Carlo, **mixtures (nuclide sums)**, `Cell.density`, per-group tallies and sources; balls off at G > 1; `run.py mgcheck` | Innovation |
| v3.1 | Design B ball step with the exact walk; collisions-replaced counters; **go/no-go report** | Innovation |
| v3.2 | Interface v3, walk data over (R, q, law), `checks/gate_v3.py` | Innovation |
| v3.3 | Model families at interface v3 (event head + generator) | Development |
| v3.4 | Accept a model; `network` uses it for multigroup balls | Both |
| v3.5 | Test problems and the race against OpenMC; final tables | Innovation |

Sections 2 to 4 specify v3.0 completely. Section 5 specifies v3.1 to v3.5 at
the level needed to start each; refine each when its turn comes.

---

## 2. v3.0 specification

### 2.1 Goal in one paragraph

Accept any OpenMC multigroup, fixed-source model with G >= 1 groups whose
materials are either one macroscopic entry or a list of nuclides, run it with
plain Monte Carlo, and match OpenMC multigroup per group. Balls are switched
off when G > 1. With a one-group library the results are bit-for-bit those of
v2.2.4.

### 2.2 In scope

- G-group libraries (`settings.energy_mode = "multi-group"`), any G >= 1.
- Per (material, group): total, absorption, scatter matrix with all Legendre
  orders; one angular law per (g -> g') pair; upscatter.
- **Mixtures:** materials built with `add_nuclide` from per-nuclide `XSdata`,
  summed exactly as OpenMC does (section 3).
- **`Cell.density`:** OpenMC's per-cell density, single value or distributed
  list (section 2.4, WP1c).
- Group index on every particle; group at birth from the source energy.
- `EnergyFilter` / `EnergyoutFilter` with the library's (or any) edges;
  per-group scores everywhere a score exists today.
- Inverse velocity, point detectors and the general scorer per group.
- Problems `mg2`, `mg8`, `mgreflector`, `mgmix`; a G-group library writer.
- `checks/mgcheck.py` and `run.py mgcheck`.

### 2.3 Out of scope (refuse clearly, record in GAPS.md)

- Any ball step at G > 1 (v3.1).
- Fission, k-eff (Stage 4); continuous energy (Stage 5).
- `representation = "angle"` libraries (already refused).
- **Several temperatures** in a library, or `settings.temperature` choosing
  between them: refuse unless exactly one temperature is present.
- Scattering multiplicity other than 1 ((n,xn)): already refused; keep it.
- `openmc.mgxs`-generated libraries need continuous-energy data, which the
  cloud container lacks; they are accepted if given, simply not generated here.

### 2.4 Work packages

Order: WP1, WP1b, WP1c, WP2, WP3, then **D2 must pass** before WP4. WP8 can be
written in parallel from the start. WP7 must exist before D1 is believed.

#### WP1: per-(material, group) cross sections and the law table

Files: `core/openmc_import.py` (`_materials`, lines 405-475; the
`Materials` dataclass, lines 73-91), `core/transport.py` (`physics()`,
line 821; `Physics`, line 135), `core/scattering.py` (`pack`, line 119).

1. Remove the refusal `if lib.energy_groups.num_groups != 1`
   (`openmc_import.py:416`). Keep every other refusal.
2. For each material, read the library data (section 3 for nuclides). With
   `xs = lib.get_by_name(name)` and density factor `dens`:
   - `sig_t[m, g] = dens * xs.total[0][g]`
   - `sig_a[m, g] = dens * xs.absorption[0][g]`
   - `S[m, g, g2, l] = dens * xs.scatter_matrix[0][g][g2][l]` (OpenMC 0.16
     layout is `[G_in][G_out][order]`, index 0 = the single temperature).
     For `histogram` and `tabular` formats the last axis is bins or points,
     not Legendre orders; the group-transfer cross section is the bin sum
     (histogram) or the trapezoid integral on [-1, 1] (tabular), exactly as
     the current one-group code does (`openmc_import.py:441-449`).
   - `sig_s[m, g] = sum over g2 of the transfer cross section S0[m, g, g2]`.
   - `q[m, g] = S0[m, g, g] / sig_s[m, g]` (store it; v3.0 does not use it,
     v3.1 does; it is part of D3).
   - one law per pair: `SC.law(fmt, xs.scatter_matrix[0][g][g2][:], tab_enable,
     tab_points, max_order)`; pairs with S0 = 0 get kind ISO and are never
     sampled.
3. Replace the per-material identity check (`openmc_import.py:465`) by the
   same check **per group**: `abs(sig_t - sig_a - sig_s) <= 1e-6 * sig_t` for
   every g. This single check catches most indexing mistakes.
4. `Materials` gains `G`, `edges` (the library's group edges, ascending in
   eV, length G+1), and arrays of shape `(n_mat, G)` for `sig_t, sig_s,
   sig_a, q, inv_vel`; `S0` of shape `(n_mat, G, G)`; `laws` becomes a list
   indexed `[m][g][g2]`.
5. Kernel data. Do **not** grow `Physics`. Instead:
   - `Physics.sig_s` and `Physics.sig_a` become 2-D `(n_mat, G)` (reshaping
     an existing field costs nothing);
   - add a new namedtuple `Groups` passed to the kernels as its own argument
     (as `tallies.MeshExtra` is):
     `Groups(G, sm_cdf, ang)` where
     `sm_cdf[m, g, :]` is the cumulative of `S0[m, g, :] / sig_s[m, g]`
     (length G, last entry exactly 1.0) and
     `ang[m, g, g2, :]` is the packed law (`core/scattering.py` layout,
     documented at its lines 28-38), padded to one common width.
   - `Physics.ang` keeps its current one-group meaning, `ang[m, :] =
     Groups.ang[m, 0, 0, :]`, so every existing one-group code path is
     unchanged.
6. Generalise `SC.pack` to return the 4-D array, allocated once.
7. Void (material -1) stays: all cross sections 0.

Invariant: with G = 1 every array equals today's values exactly.

#### WP1b: mixtures (nuclide sums)

File: `core/openmc_import.py`, same function. Full rule in section 3.

1. Remove the refusal "material must hold exactly one Macroscopic and no
   nuclides" (`openmc_import.py:428-431`). Keep a refusal for a material that
   has **both** a macroscopic entry and nuclides, and for one with neither.
2. For a material with nuclides: get each nuclide's `XSdata` by name from the
   library and its atom density N_i (section 3.2), then sum per group and per
   scatter entry (section 3.3). The result fills the same arrays as WP1, so
   nothing downstream knows.
3. Refuse, with OpenMC's reasons, when the nuclides of one material use
   different scatter formats, or histogram/tabular data with different
   numbers of bins or points, or different group structures.
4. `add_element` expands to natural isotopes by name; in multigroup mode
   those names must exist in the library. If any nuclide name is missing
   from the library, refuse with a message naming it.
5. The Legendre `max_order` truncation (`settings.max_order`) is applied
   **after** summing, exactly once.

#### WP1c: `Cell.density`

Files: `core/openmc_import.py` (cell import), `core/geometry.py` (cells and
distributed materials).

OpenMC 0.16 lets a cell carry `density` (one value, or a list per distributed
instance). OpenMC then multiplies the material's stored macroscopic data by
`density / material_density` for particles in that cell
(`src/mgxs.cpp`, `Mgxs::calculate_xs`, `* p.density_mult()`). gmc3d today
never reads it, so the answer is silently wrong.

Implement it by **derived materials**:

1. At import, for every distinct (material, density factor) pair, create a
   derived material whose arrays are the parent's times the factor.
2. Point the cell (or each distributed instance, using the existing
   distributed-material path from v1.4.1) at the derived material.
3. Keep a map `derived -> parent` and use it in `MaterialFilter` and
   `MaterialFromFilter` so tallies still report the user's material ids.
4. If the factor is 1 for every cell, no derived material is made and the run
   is bit-identical.

#### WP2: the group on every particle

File: `core/transport.py` (`Particles`, line 122; `_birth`, line 306;
`_start`, line 318; every place that copies particle state).

- Add `eg` (int64) to `Particles`. It is set at birth (WP5), carried through
  flights, scatters, crossings, reflective/white/periodic jumps and the ball
  wait block, and read wherever a cross section is read.
- Nothing else in `Particles` changes.

#### WP3: flight, collision and group transfer

File: `core/transport.py` (`_track`, line 335; flight at lines 521-523; the
scatter block at about lines 601-620; ball finish at lines 350-360).

1. Every read `ph.sig_s[mat]` / `ph.sig_a[mat]` becomes `[mat, eg]`
   (`core/transport.py:353` and `:521-522`; grep `core/` for `sig_s[` and
   `sig_a[` to be sure none is missed).
2. Flights stay at the scatter rate; absorption stays a weight.
3. At a scatter, when `G > 1` only:
   1. draw `g2` from `Groups.sm_cdf[mat, eg, :]` (one uniform, linear search
      over G; G <= 70 in practice);
   2. draw mu from `Groups.ang[mat, eg, g2]` with the existing
      `SC.sample_mu` logic (generalise it to take the 4-D row, or pass the
      row slice);
   3. rotate the direction as today; set `eg = g2`.
   When `G == 1` run today's code path unchanged, drawing exactly the same
   random numbers. **D2 depends on this.**
4. The tally kernels take `sa, ss` as scalars (`score_segment`,
   `score_ball`, `score_ball_mesh` in `core/tallies.py`, about lines 716,
   861, 880); only their call sites change.

#### WP4: energy filters with G bins

Files: `core/openmc_import.py` (`_filter`, energy branch at lines 805-811),
`core/tallies.py` (`compile_layouts`, `f_lut` at lines 225 and 282;
`_combos`, line 401; its five call sites at lines 731, 756, 772, 875, 898),
`core/ext.py` (`X_ENERGY`, lines 285 and 999).

1. An energy filter's bins are mapped to groups once: for each group g, the
   bin that contains it, or -1. OpenMC gives a multigroup particle the
   **midpoint of its group** as its energy, so use
   `bin(g) = searchsorted(filter_edges, 0.5*(e_g + e_{g+1}), side="right") - 1`,
   with -1 outside. (This generalises today's one-group rule at line 809.)
2. `f_lut[t, j, :G] = bin(g)` for energy filters; allocate the last axis as
   `max(n_cells, n_mats, n_surfs, G, 1)`.
3. `_combos` gains an `eg` argument and the `F_ENERGY` branch reads
   `L.f_lut[t, j, eg]` (line 463). Update all five call sites.
4. `EnergyoutFilter`: the bin of the group **after** the scatter. Only the
   scatter-type scores use it, as in OpenMC.
5. ext.py: its `X_ENERGY` and `X_FIXED` branch reads the particle's group the
   same way.
6. **Sharp edge:** one missed call site silently scores every group into one
   bin. D1's per-group check and a one-off test ("a 2-group run puts nonzero
   flux in both bins") catch it.

#### WP5: source group spectrum

File: `core/sources.py` (`Sites`, line 87; independent-source drawing near
lines 270-390; constraints near line 540; MCPL near line 440).

1. `Sites` gains `eg` (int64, shape (n,)).
2. Draw the source energy E from the OpenMC energy distribution as the
   existing distribution code does (`Discrete`, `Uniform`, `Mixture`,
   `Tabular`, `Watt`, `Maxwell`, etc. are already parsed), then map it to a
   group with OpenMC's rule: the group whose `[e_g, e_{g+1})` contains E
   (OpenMC's `lower_bound_index` on the group edges). Energies outside all
   groups: refuse at import if the distribution's support lies outside;
   otherwise resample as OpenMC does.
3. Energy biasing weights are already applied by `_extra_weight` (line 359).
4. `energy_bounds` constraints become a real filter (today: "not used", line
   540-543).
5. MCPL sites map their own energy the same way.
6. Remove the one-group midpoint assumption from `Materials.energy`
   (`openmc_import.py:81-83`); keep `edges` instead.

#### WP6: inverse velocity, point detectors, general scorer

Files: `core/transport.py` (`_iv`, line 199; `Detectors.sig_t`, line 156;
detector calls at lines 395, 401, 606-608, 755, 768), `core/detectors.py`
(`transmission`, `score`, `score_aniso`, `score_birth`, `score_white`, lines
123-270), `core/ext.py`.

1. Inverse velocity per (material, group).
2. Point detectors: a next-event estimator from a collision in group g scores
   in the group **after** the scatter, and its transmission uses
   `sig_t[mat, g2]` along the line. Concretely:
   - for an isotropic law per pair, the detector contribution is
     sum over g2 of `(S0[m,g,g2] / sig_s[m,g]) * pdf_{g->g2}(mu_det) *
     transmission_{g2} / (r^2)`, scored into group g2's bin;
   - simplest correct implementation: loop over g2 (G is small).
   `Detectors.sig_t` becomes `(n_mat, G)`.
3. Source-birth detector scoring uses the birth group.

#### WP7: balls off at G > 1

File: `core/transport.py` (`physics()` and `run()`).

If `G > 1`: `ball_on = False`, plus one warning in the style of the existing
ext-tally and anisotropic-mesh warnings ("balls are off at G > 1 until v3.1").
`r_star`/`r_max` code untouched.

#### WP8: problems and library writer

Files: `problems/common.py`, new `problems/mg.py`, `problems/__init__.py`
(`PROBLEMS`, line 18).

1. `many_group_materials(name, edges, spec)` writes a G-group
   `openmc.MGXSLibrary` to `data/mgxs/<name>.h5`. `spec` maps a material name
   to `(sigma_a[G], S0[G][G], law per pair)`; total is computed as
   `sigma_a + row sums`. The one-group writer (`one_group_materials`,
   `common.py:74`) is the template.
2. `nuclide_materials(name, edges, nuclides, materials)` writes per-nuclide
   `XSdata` (microscopic, barns, with `atomic_weight_ratio`) and materials
   built with `add_nuclide` and a density. Used by `mgmix`.
3. `group_filter(edges)` helper returning an `openmc.EnergyFilter`.
4. Problems, each a builder returning an `openmc.Model`:
   - **mg2**: 2-group slab shield, one source group, downscatter only.
   - **mg8**: 8-group graphite block, q per group spanning about 0.5 to 0.99
     (so v3.1 inherits a range of q), upscatter in the two lowest groups,
     anisotropic (P1) fast-group scattering.
   - **mgreflector**: the C5G7 moderator and guide-tube 7-group cross
     sections as a fixed-source reflector (box source in one corner,
     reflective symmetry planes). Take the numbers from the published C5G7
     benchmark specification (NEA/NSC/DOC(2003)16), table of moderator and
     guide-tube data.
   - **mgmix**: 2- or 4-group B4C-like absorber slab with a water-like
     moderator, where B4C is written as nuclides (B-10, B-11, C) with atom
     densities, and a twin model `mgmix_macro` with the same material
     pre-summed into one macroscopic entry (for D7).
5. Register all in `PROBLEMS`.

#### WP9: mgcheck

Files: new `checks/mgcheck.py`, `run.py` (new `cmd_mgcheck` and parser,
near the others at lines 169-523).

- Reuse `checks/openmc_ref.py` (`run`, `read`), `checks/compare.py`
  (`compare`, `z_scores`) and `checks/validate.py`'s pass rule (`verdict`,
  `P_FAIL = 1e-3`, chi-squared over bins).
- Run OpenMC with **survival biasing on** (`settings.survival_biasing =
  True`), so its variance is comparable with ours. Say so in the check's
  header. Means must agree either way; a mean difference is a bug.
- Output: one table per problem with rows (group, score, ours, OpenMC, z,
  chi2/dof), the verdict, and a timing row (seconds per history, ours at G
  vs ours on the same geometry at G = 1).
- `python run.py mgcheck [--problems mg2 mg8 mgreflector mgmix]`.

#### WP10: docs and version

`VERSION` -> `3.0.0`; `CHANGELOG.md` entry with what was run and the numbers;
`GAPS.md` updated (section 2.3 items; "balls at G > 1"; self-shielding is a
property of the library); `README.md` gains a multigroup paragraph;
`ACCEPTED_INPUTS.md` lists the new accepted inputs.

### 2.5 Definition of done

| # | Test | Passes when |
| --- | --- | --- |
| D1 | `run.py mgcheck` on mg2, mg8, mgreflector, mgmix | Every per-group bin of flux, absorption, leakage, currents: chi2 over the bins within the `P_FAIL = 1e-3` rule, no single bin beyond 5 sigma |
| D2 | One-group regression on all 9 existing problems (sphere, slab, curved, nested, lattice3d, cask, tilted, hexcore, sector), plain MC and exact balls | Tallies **bit-identical** to a stored v2.2.4 baseline |
| D3 | Library read-back | Our sig_t, sig_a, S0, q and law moments equal OpenMC's library values to 1e-12 relative, per material and group |
| D3b | Mixture read-back | For mgmix, an OpenMC run's tally ratio `total / flux` per (cell, group) equals our summed sig_t to 1e-9 relative (track-length estimator, constant cross section: the ratio is exact) |
| D4 | Source spectrum | Birth-group shares from a `Discrete` energy source equal OpenMC's own source bank shares within statistics |
| D5 | Balls off | Ball-step counter is 0 when G > 1 |
| D6 | Cost | Per history, at most 1.3x the G = 1 time on the same geometry |
| D7 | Mixtures | `mgmix` and `mgmix_macro` give identical tallies (same seed, bit for bit or to 1e-12); mgmix matches OpenMC per group (D1 rule) |
| D8 | `Cell.density` | A problem with a cell density factor 0.5 matches OpenMC per group; with factor 1 everywhere, bit-identical to no density |
| D9 | Unit tests | `pytest tests -q` all pass, plus new tests: `tests/test_multigroup_v30.py` (WP1, WP1b, WP4 mapping, WP5 mapping, D3, D3b) |

**D2 baseline:** before changing any code, run the nine problems at fixed
seeds and save every tally to `gmc3d/tests/baseline_v2.2.4.npz`. `*.npz` is
gitignored repo-wide (`.gitignore` line 10): add the line
`!gmc3d/tests/baseline_*.npz` to `.gitignore`, or store it as JSON. Commit it
on the local `v3-multigroup` branch as the first commit of v3.0.

### 2.6 Risks specific to v3.0

| Risk | Effect | Guard |
| --- | --- | --- |
| `[g][g2]` swapped in the 4-D law table | Group-to-group transfer looks "diffuse" but wrong | D3 per pair before any transport run |
| A missed `_combos` call site | Every group lands in one bin | D1 per group; the 2-bin nonzero test |
| An extra random draw at G = 1 | D2 fails and looks like a physics bug | Gate every group draw behind `if G > 1`; run D2 on `slab` first |
| New arrays on `Physics` | D6 fails | The separate `Groups` tuple; time `slab` before and after |
| Atom densities computed differently from OpenMC | mgmix off by a constant factor | D3b checks the summed sig_t directly against OpenMC |
| Stale Numba cache | Old code passes D2 | Delete `*.nbi`/`*.nbc` before each D2 run |

Size: about 1,100 to 1,200 changed lines; 5 to 7 focused days.

---

## 3. Mixtures: the exact rule

### 3.1 What OpenMC 0.16.0 does (read from its source, 2 Dec 2026)

| When | Where | What |
| --- | --- | --- |
| Start-up, once | `src/mgxs_interface.cpp`, `create_macro_xs()` (line 118), only caller `MgxsInterface::init()` (line 92), only caller `finalize_cross_sections()` (`src/cross_sections.cpp`, line 345) | Builds one macroscopic data set per material from its nuclides and atom densities |
| The sum | `src/mgxs.cpp`, `Mgxs` constructor and `Mgxs::combine`; `src/xsdata.cpp`, `XsData::combine` (line 589) | `total += N_i * total_i`, `absorption += N_i * absorption_i` |
| Scatter sum | `src/scattdata.cpp`, `ScattData::base_combine`, called from the Legendre (line 373), Histogram (587) and Tabular (805) `combine` | Sums the whole `[g][g2][l]` array with weights N_i; refuses mixed formats or different orders |
| During the run | `src/mgxs.cpp`, `Mgxs::calculate_xs` | A lookup by (temperature index, angle index, group), times the cell density factor. Never re-sums |
| Collision | `src/physics_mg.cpp`, `collision_mg` (line 26), `scatter` (line 84) | Uses the material's summed data; no nucleus is ever sampled |

### 3.2 Atom densities

N_i is in atoms per barn-cm, as OpenMC's `Material::finalize()` /
`normalize_density()` computes it (`src/material.cpp`). Reproduce that
function exactly: from the material's density and units (`atom/b-cm`,
`atom/cm3`, `g/cm3`, `kg/m3`, `sum`) and each nuclide's percent and type
(`ao` or `wo`), using each nuclide's `atomic_weight_ratio` from its `XSdata`
for mass-based units. D3b verifies the result against OpenMC.

### 3.3 Formulas

For every group g, outgoing group g2 and scatter index l (Legendre order, bin
or point, depending on the format):

```
sig_t[g]          = sum_i N_i * sigma_t_i[g]
sig_a[g]          = sum_i N_i * sigma_a_i[g]
S[g, g2, l]       = sum_i N_i * sigma_s_i[g, g2, l]
```

Derived, no extra rule:

```
S0[g, g2] = transfer cross section from S[g, g2, :] (l = 0 for Legendre,
            bin sum for histogram, trapezoid for tabular)
sig_s[g]  = sum_g2 S0[g, g2]
q[g]      = S0[g, g] / sig_s[g]
g_l       = S[g, g, l] / S[g, g, 0]       (Legendre moments of the in-group law)
```

This is exact in multigroup: the chance of a collision in a thin layer is the
sum of each nuclide's chance, and a collision outcome's probability is the
N_i-weighted sum of each nuclide's outcome; nothing later depends on which
nucleus was hit.

Limits, written into GAPS.md:

- Self-shielding is a property of the library: per-nuclide group data made
  for a nuclide alone over-predicts absorption for strong resonance absorbers.
  OpenMC has the same limit.
- Continuous energy cannot be pre-summed (OpenMC sums at the current energy
  and samples a nucleus at every collision); that is Stage 5.

---

## 4. v3.0 checklist for the implementer

1. Read `README.md`, `GAPS.md`, `ACCEPTED_INPUTS.md`, `handover/HANDOVER.md`.
   Then create the local branch (section 0.2, rule 1): `git switch -c
   v3-multigroup`.
2. Create the D2 baseline (section 2.5) and commit it with the `.gitignore`
   exception.
3. WP1 + WP1b + WP1c + WP2 + WP3. Delete the Numba cache. Run D2 on `slab`,
   then all nine. Must be bit-identical.
4. WP8 problem builders and library writers (can be done earlier).
5. D3 and D3b read-back tests.
6. WP4, WP5, WP6, WP7.
7. WP9 mgcheck; run D1, D4, D5, D6, D7, D8.
8. `pytest tests -q`.
9. WP10 docs, version 3.0.0, committed on the local `v3-multigroup` branch
   (`git tag v3.0.0` locally). Do not push.
10. Report to Phani: what was run, the tables, what failed and why, what is
    left in GAPS.md.

---

## 5. v3.1 to v3.5

### 5.1 The model idea (Design B), for reference

A ball step stays in one group. It ends when the neutron **escapes** the ball
or **scatters out of its group** inside it. Plain Monte Carlo then picks the
new group and direction, and a new ball can start there.

One step in group g of material m:

1. radius from the distance field (cm); R = radius x sig_s[m, g];
2. q = q[m, g]; g1..g12 = Legendre moments of the g -> g law (normalised by
   its l = 0 term, truncated or padded to 12);
3. the walk: at each collision, stay in group with probability q (direction
   from the g -> g law), else the step ends at that collision;
4. on escape: outputs (cos_n, mu, phi, s), as interface v2;
5. on out-scatter: outputs (r/R, cos_p, two direction angles, s); then plain
   MC samples g2 from row g of S0 excluding the diagonal, i.e. with
   probability `S0[g, g2] / (sig_s[g] - S0[g, g])`, and the direction from the
   g -> g2 law;
6. absorption stays outside: weight x exp(-(sig_a[g] / sig_s[g]) x s); flux in
   group g gets the path s.

Checks built into the idea: at q = 1 it is exactly the v2 walk; and
P(escape | R, law, q) = E[q^K], where K is the number of collisions of the
pure in-group (q = 1) walk before it exits.

### 5.2 v3.1: Design B with the exact walk

- `ball/walk.py`: `walk_b(R, q, ang_row, state, i)` and a batched
  `walk_b_many`, returning (event, outputs, s, collisions). The first two
  collisions are walked exactly as in v2.1.3 (`first_scatter_aniso`).
- `ball/oracle.py`: `sample_b(...)`.
- `core/transport.py`: at G > 1 allow balls again; on READY with event
  out-scatter, place the particle at the collision point, sample g2 and the
  direction by plain MC, continue tracking; on escape, as today.
- Counters: collisions replaced per step, per (material, group), into the
  run summary (requirement S3-VAL-2).
- Done when: exact-walk balls match plain MC (mgcheck rule) on every v3.0
  problem including mgmix; q = 1 reproduces the v2 walk bit for bit;
  the **collisions-replaced report** is written.
- **Gate: Phani's go/no-go** on that report before any v3.2 work. If no-go:
  Design A (per-material model through all groups) or write up Design B's
  limits as a result.

### 5.3 v3.2: interface v3, data, gate3

- `ball/interface.py`: `MG_INTERFACE_VERSION = 3`; inputs `log R`,
  `log(1-q)`, `g1..g12` (14); outputs: event (0 escape, 1 out-scatter) plus
  (cos_n, mu, phi, s) or (r/R, cos_p, a1, a2, s); `check_mg_outputs`.
- `ball/data.py`: `make_mg(n, r_min, r_max, q_range, laws, seed)` with
  held-out laws and q values; a data hash; q near 1 sampled densely.
- `checks/gate_v3.py` (`run.py gate3 <model>`): gate2's per-cell checks per
  (law, R, q) bin, plus:
  - escape probability vs the exact walk;
  - **escape probability vs E[q^K]** computed from v2 walk data (K recorded
    per walk);
  - out-scatter position and direction distributions (KS);
  - the two-condition rule Phani chose for v2 (|z| > 3.29 AND an absolute
    tolerance, values set from v3.1's numbers).
- Done when: data reduces to v2 at q = 1; gate3 passes the exact walk itself.

### 5.3a v3.2 decisions (Phani asked Innovation to take these, 4 Dec 2026)

Taken from the implementer's "Decisions v3.2" list. Each is final unless
its stated condition fails; then stop and ask Phani.

1. **v3.1 go/no-go: conditional GO for Design B.** Conditions, all from the
   v3.1 report: exact-walk balls pass mgcheck on every v3.0 problem; q = 1
   is bit-identical to v2; and in the material/group pairs where balls fire
   most, the mean collisions replaced per step is >= 3. If the last one
   fails on most of the flux-carrying groups, Design B cannot pay for
   itself: stop and bring Design A to Phani (decision 12).
   The collisions number is a **report figure for Phani, not a pass/fail
   check of any problem**, and it is judged on the realistic problems
   (mgreflector, mgmix) per (material, group), not on mg8 or mg2: those
   are synthetic tests built to span q from 0.5 up, so a low average there
   is expected (4 Dec 2026: mg8 averaged 2.18; correctness checks decide
   mg8).
2. **Mesh policy: cap now, multigroup profile table later. No walk-point
   output.** The model never has to expose a point of the walk: v1/v2 do
   not either. The profile rule needs only s from the model; the position
   comes from a table. For Design B that table must answer "where is a walk
   still inside the ball AND still in its group at path length l", i.e.
   Q(r | l, R, q), built from exact Design B walks with an isotropic
   in-group law (`ball/profile.py` gains a q axis; `checks/mesh_profile.py`
   is re-run per q). So it is **not** an interface change and does not
   block interface v3. v3.2-v3.4 use the cap (a ball in a mesh-tallied
   region is held to one voxel). The q-axis table is its own version after
   v3.4 and before the v3.5 race (shielding results are flux maps, so the
   race needs full-size balls). Anisotropic in-group laws stay capped in
   meshes, as in v2. GAPS.md records the cap until then.
3. **Interface v3 outputs.** First the event (0 escape, 1 out-scatter).
   - Escape: (cos_n, mu, phi, s), exactly interface v2, phi in [0, pi].
   - Out-scatter, 5 numbers: (rho = r/R, cos_p, cos_d, phi_d, s).
     cos_p = cosine between the start direction u0 and the collision
     point's position vector; cos_d = cosine between u0 and the direction of
     the flight that ended at that collision; phi_d in [0, pi] = angle of
     that direction about u0, measured from the (u0, position) plane.
     The position's own azimuth about u0 is uniform and the mirror sign of
     phi_d is +/- with probability 1/2, both by symmetry: **the driver draws
     them, the model does not**. Plain MC then samples g2 and the new
     direction from the g -> g2 law about the pre-collision direction.
   - All angles in [0, pi]; the encoding (logit etc.) is the model's choice.
4. **Inputs: as written,** log R, log(1 - q), g1..g12 of the in-group
   g -> g law normalised by its l = 0 term (14 inputs). R range as
   interface v2 (`ball/interface.py` INPUTS["R"]).
5. **gate3 rule:** the v2 two-condition rule. A check fails only if
   |z| > 3.29 AND the absolute error exceeds: 0.005 on P(escape) (also vs
   E[q^K]); KS > 0.03 on every escape and out-scatter output; 2% on the
   absorbed share (as v2). These tolerances may be tightened from the v3.1
   numbers, never loosened without Phani.
6. **Event: a direct event head** (Linear + sigmoid, BCE). The
   K-distribution head is the fallback only if gate3 shows an escape bias
   the event head cannot remove after one round of fixes.
7. **Data:** q drawn with log(1 - q) uniform on [log 1e-3, log 0.5] (dense
   near 1), plus q = 1 rows (they must reproduce v2: a parity check). R as
   v2. Same size as v2 (about 40M rows), data hash in the interface commit.
   **Balls are used only where q >= 0.5** (below that a step replaces under
   2 collisions on average and cannot pay); plain MC otherwise.
8. **Held out:** v2's `laws.held_out()` laws, plus every law and q of the
   v3.0 test problems (mg2, mg8, mgreflector, mgmix): test-problem data
   never trains a model.
9. **Families:** cVAE and nflow first (the two accepted at v2), same
   fairness rules (same data and split, weights within +/-20%, same step
   budget, 2 seeds).
10. **Success bar for v3.4:** gate3 pass + mgcheck pass on every v3.0
    problem with `network`. Speed is measured and reported in v3.5 (FOM vs
    our plain MC and vs OpenMC), not a v3.4 condition.
11. **GPU:** CPU accuracy first. GPU timing in v3.5, as in v2 (gpubench).
12. **Design A trigger:** decision 1's collisions condition fails, or gate3
    escape bias persists after the fallback in decision 6. Either way stop
    and take it to Phani; do not switch designs alone.
13. (Mesh priority: covered by decision 2.)
14. **OpenMC environment:** the LD_LIBRARY_PATH/LD_PRELOAD workaround for
    the C API is machine-specific: document it in the run notes of the
    local branch (README "local setup" lines), no repository script.

### 5.4 v3.3: model families (Development)

- Architecture: shared trunk MLP on the 14 inputs -> h; event head (Linear,
  sigmoid) -> P(escape); generator conditioned on (h, event) producing 4 or 5
  numbers, as two decoders or one 5-slot decoder with the 5th masked on
  escape. Loss = BCE(event) + the family's loss (flow NLL, cVAE ELBO, CFM)
  given the true event (teacher forcing).
- Families: cVAE and nflow first (Phani's decision 6), same fairness rules as
  v2 (same data and split, weights within +-20%, same step budget, 2 seeds).
- Optional design (to decide with Phani): an event head that predicts the
  distribution of K instead of P(escape) directly, so P(escape) = E[q^K] is
  computed exactly for any q.

### 5.5 v3.4: accept a model

`network` backend uses the accepted model for multigroup balls; GPU path as
v2.2 (batches in flight, overlap). Gate: gate3 at the agreed rule plus
mgcheck with the model; Phani accepts, as for m2.1.

### 5.6 v3.5: results

The four problems plus any approved benchmark, raced against OpenMC
multigroup (analog and implicit capture), median of 3 seeds, same session,
CPU and GPU rows; the final collisions-replaced table; the SRS done line.

---

## 6. Benchmarks (for the thesis)

- One group (fits v2.2 already, separate version if Phani asks): Reed's 5-region
  slab; Kobayashi problems 1-3, cases (i) and (ii). Specification and
  reference tables: NEA/NSC/DOC(2000)4,
  https://cms.oecd-nea.org/upload/docs/application/pdf/2020-01/nsc-doc2000-4.pdf.
  Cite Reed, Nucl. Sci. Eng. 46, 309 (1971), doi:10.13182/NSE46-309, and
  Kobayashi et al., Prog. Nucl. Energy 39(2), 119 (2001),
  doi:10.1016/S0149-1970(01)00007-5.
- Multigroup: C5G7 materials (`mgreflector`) and our own libraries, always
  against OpenMC multigroup on the same library.
- Continuous energy: Stage 5, future work.
