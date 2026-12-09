# Function reference

Every public function and class, for looking things up. Escape pairs are (esc_Z, esc_X) = (Z errors, X errors).
Terms: [CONCEPTS.md](CONCEPTS.md); a walk-through: [GETTING_STARTED.md](GETTING_STARTED.md).

Top-level imports: `from embedfind import find_embedding, verify, Embedding, InnerCode, Code, BBCode, TricycleCode,
QuadcycleCode, CheckSpec, Automorphism, Budget, Resources, SpectatorRule, SearchResult, detectors, Detector, hosts,
inner_codes, gf2`.

Contents: [Search](#search) · [Verification](#verification) · [Embeddings and files](#embeddings-and-files) ·
[Detectors](#detectors) · [Host codes](#host-codes) · [Inner codes](#inner-codes) · [Symmetries](#symmetries) ·
[Figures and text](#figures-and-text) · [Stim export](#stim-export) · [Command line, GUI and jobs](#command-line-gui-and-jobs) ·
[Lower-level pieces](#lower-level-pieces)

---

## Search

```python
find_embedding(host, inner, copies=1, distance=3, *, method="auto", placement="free", resources=Resources(),
               detectors="checks+spectators", readouts=None, spectators=SpectatorRule(), symmetry="auto",
               budget=Budget(), seed=0, solver=None, progress=None, isolate=True, init=None) -> SearchResult
```

Searches for `copies` copies of `inner` in `host` with escape distance ≥ `distance` in the model `detectors`, within
`budget`. Result `"found"` (verified) or `"not_found_within_budget"`; never a claim that none exists.

| argument | meaning |
|---|---|
| `distance` | required escape distance d_t: 3, 4 or 5, at most the inner distance |
| `method` | `"auto"` (below), `"sat"` (one SAT model), `"sat-sym"` (symmetric SAT sweep), `"anneal"` (annealing only) |
| `placement` | `"free"`, or one list per copy with the host qubit of every inner position (then only roles are searched) |
| `resources` | allowed roles and Bell pairs (`Resources`) |
| `detectors` | `"checks+spectators"` (default), `"checks"`, `"checks+readouts"`; annealing supports the first two |
| `readouts` | `{"x": [support, ...], "z": [...]}` for `"checks+readouts"` (SAT methods only) |
| `spectators` | `SpectatorRule`, e.g. `max_zero_fixed=0` for all spectators in \|+̄⟩ |
| `symmetry` | `"auto"` (`symmetry.host_group`), `"none"`, `"nauty"`, or a list of `Automorphism` |
| `seed` | random seed; other seeds can give other embeddings or another outcome |
| `solver` | `None` (kissat if found, else `"pysat:cadical195"`), `"kissat"`, `"pysat:<name>"` |
| `progress` | callable, receives `{"attempt", "cpu_used", "cpu_budget"}` after every attempt |
| `isolate` | run the whole search in a child process under a hard CPU limit (budget + max(30 s, 10 %)) |
| `init` | an `Embedding` to start annealing from (e.g. `SearchResult.best_state`) |

Raises `ValueError` if no embedding can exist for size reasons (too few host qubits, inner distance below
`distance`), for an unknown `method`, or for `distance` outside 3..5.

**`method="auto"`.**
- n ≤ 50: SAT (half of the budget), then annealing; for d_t ≥ 4, SAT with lazy cuts.
- n > 50, d_t = 3: annealing (60 %), then the symmetric SAT sweep. With `SpectatorRule(max_zero_fixed=0)`: symmetric
  annealing (50 %), free annealing (30 %), then the symmetric SAT sweep with 5 detector slots.
- n > 50, d_t ≥ 4: annealing from a free placement (50 %), then a second seed restarting from the current state;
  with `init=`, annealing from it (code qubits may move); with `placement=`, roles only. d_t = 5 annealing runs in the
  model `"checks+spectators"` only.

**Options** (frozen dataclasses, `embedfind.options`):

- `Resources(roles={"zero","plus","bell","ghz_x","ghz_z"}, bell_candidates="any", max_bell=None, max_ghz=None)`.
  `bell_candidates`: `"any"`, `"local"` (pairs that share a host check) or a tuple of pairs. `describe()`.
- `SpectatorRule(max_zero_fixed=None, prefer_plus=10.0, spectator_distance="min_target")`.
  `max_zero_fixed`: upper limit on f_Z (None = none, 0 = all \|+̄⟩). `prefer_plus`: annealing penalty per \|0̄⟩
  spectator.
- `Budget(cpu_seconds=600, per_instance_seconds=300, max_instances=None, processes=1)`. `processes` is reserved.

**Results:**

- `SearchResult`: `status`, `embedding`, `report` (`VerificationReport`), `scope` (the question in words), `attempts`,
  `cpu_seconds`, `best_cost` (lowest annealing harm), `best_state` (lowest-cost annealing state when not found; not
  verified), `summary()`.
- `Attempt`: `method`, `instance`, `outcome` (`sat` / `unsat` / `timeout` / `found` / `anneal_stop` / `skipped` /
  `cpu_limit` …), `complete` (no restriction beyond the question; information only), `restrictions`, `cpu_seconds`,
  `stats`, `to_dict()`.

## Verification

```python
verify(emb, *, distance=None, detectors=None, wmax=8, stim_check=False, spec_wmax=8, count_weights=True)
    -> VerificationReport
```

Checks an embedding exactly, from scratch: roles, inner consistency, target logicals (C1), the inner check action (C2),
escape distance in all three detector models, spectators and two counting identities.

- `distance`: d_t; default the embedding's claim, else d_Q. Allowed 2 ≤ d_t ≤ d_Q, d_t ≤ 5 (`ValueError` otherwise;
  `verify.resolve_distance(emb, distance)`).
- `detectors`: the model that decides `ok`; default the embedding's claim, else `"checks+spectators"`.
- `wmax`: largest error weight searched; larger escape distances are `None`.
- `stim_check`: also compare with stim's fault distance of the model circuit (needs stim).
- `count_weights`: harmful-error counts per weight in every model.

`VerificationReport` fields:

| field | content |
|---|---|
| `ok` | all checks pass and escape ≥ d_t in `model` |
| `partition_ok` | every host qubit has exactly one role |
| `c1` | target logicals: `x_exists`, `z_exists`, `pairing_delta`, `not_stabilizer`, `inner_consistent`, `ok` |
| `c2` | the inner fault-tolerant check acts as intended (`ok` None = not verifiable) |
| `c3_strict` | only for inner codes with `full_lift`; else None |
| `dims` | dimensions of the detector and fixed groups, consistency flags |
| `escape` | `{model: (esc_Z, esc_X)}` for `"checks"`, `"checks+readouts"`, `"checks+spectators"` |
| `escape_per_target` | `[(esc_Z, esc_X)]` per copy, in `model` |
| `witnesses` | per model: a minimum-weight harmful error and the target representatives |
| `spectators` | `f_X`, `f_Z`, `other`, `k_host`, `targets`, `needs_sign_readout`, `spectator_escape` (per model, with `S2_ok`) |
| `identities` | sum rule f_X + f_Z = k − m, detector identity |
| `harm_counts` | `{model: {"Z_errors"/"X_errors": {w: count}}}`, w ≤ min(d_t, 4) |
| `distance`, `inner_distance`, `model` | d_t, d_Q, the deciding model |
| `stim_crosscheck`, `notes`, `seconds` | stim result, remarks (e.g. lower bounds), wall time |
| `to_dict()` | JSON-able dict |

Helpers in `embedfind.verify`: `min_weight(D, Lrows, allowed, wmax)`, `enum_undetected(D, allowed, wmax≤4)`,
`harm_counts_by_weight(D, allowed, targets, wmax)`, `target_representatives(emb, rule)`, `check_inner_action(inner)`,
`MODELS`.

## Embeddings and files

```python
Embedding(host, inner, copies, zero=(), plus=(), bell=(), ghz_x=(), ghz_z=(), readouts_x=(), readouts_z=(),
          meta=None, distance=None, detectors=None)
```

`copies[c][p]` is the host qubit of inner position p in copy c. The constructor checks that the roles partition the
host qubits (`ValueError` otherwise); it does not check code properties (use `verify`). `distance` / `detectors`:
the escape distance the embedding claims and the model of that claim.

| member | content |
|---|---|
| `m`, `n`, `S` | number of copies, host qubits, code-region qubits (copy-major) |
| `counts()` | qubits per role: `code`, `per_copy`, `zero`, `plus`, `pairs`, `ghzX`, `ghzZ`, `n` |
| `roles()` | role code per host qubit (0 code, 1 \|0⟩, 2 \|+⟩, 3 Bell, 4 GHZ_X, 5 GHZ_Z) |
| `targets(rule="fewest_code_then_weight")` | `(xs, zs, info)`: target supports per copy |
| `check_targets(xs, zs)` | check given targets against C1 |
| `save(path, targets=None, report=None)` | JSON, schema `embedfind.embedding/2` |
| `Embedding.load(path, check_targets=True)` | read schema /2 or /1; checks the host fingerprint and stored targets |
| `plot(...)` | figure (see [Figures](#figures-and-text)) |
| `qubit_names(qs)`, `same_roles(other)` | display names; equality of two embeddings |
| `outside_rows(kind)`, `inner_matrices()`, `lift(M)`, `readout_matrix(kind)` | linear-algebra views |

**File format**: [FILE_FORMAT.md](FILE_FORMAT.md). Schema `embedfind.embedding/2` is written; `/1` is also read
(as d_t = 3, model `"checks+spectators"`). Lower-level functions in `embedfind.io`: `save_embedding`,
`load_embedding`, `embedding_to_dict`, `embedding_from_dict`, `host_spec`, `host_from_spec`, `inner_from_spec`.

## Detectors

```python
detectors(emb, side="X", model=None) -> list of Detector
```

A basis of the detector group of an embedding: the operators whose measured value is fixed by the preparation.
`side="X"`: X-type detectors (they catch Z errors); `"Z"`: Z-type (catch X errors). `model` defaults to the
embedding's own. Host-check detectors (labels `D1`, `D2`, …; a basis of D_X = F_X ∩ rs H_X) come first, then, in the
model `"checks+spectators"`, the fixed spectator logicals (`S1`, …; a basis of F_X modulo D_X), or the readouts
(`R1`, …) in `"checks+readouts"`. The basis is not unique; for groups of up to 2^16 elements the returned one has
minimum total weight (spectators: lowest-weight representatives modulo D_X).

`Detector`: `label`, `side`, `kind` (`"checks"`, `"spectator"`, `"readout"`), `qubits` (host qubits), `weight`,
`checks` (rows of H_X or H_Z whose product it is; a fewest-checks choice), `check_names`, `describe(host)` (one line,
e.g. `D1 (weight 6) = Z30; on L01 L30 L35 R20 R30 R43`). The number of host-check detectors equals
`verify(emb).dims["dim_DX"]`; with spectators, `dims["dim_FX"]`. Figures draw them with
`plot_embedding(..., detectors_x=[...], detectors_z=[...])`.

## Host codes

- `Code(HX, HZ, name=None, automorphisms=None)`: any CSS code. `n`, `k`, `HX`, `HZ`, `rank_HX`, `rank_HZ`,
  `logical_basis()`, `distance(basis="both", max_w=16)` (exact (d_X, d_Z) by SAT, None = > max_w),
  `is_stabilizer(v, kind)`, `is_logical(v, kind)`, `fingerprint()`, `qubit_name(q)`, `check_name(typ, r)` (name of
  row r of H_X or H_Z: `X03` for BB hosts, `X(0,1,0)` / `ZII(0,1,0)` for tricycle, `XIV(...)` for quadcycle, `X3`
  otherwise), `spec()`.
- `BBCode(l, m, A, B, name=None, naming="standard")`: bivariate bicycle code, H_X = [A | B], H_Z = [Bᵀ | Aᵀ]; A, B as
  exponent pairs (a, b) of x^a y^b (Bravyi et al.). Qubit names `L(a,b)` / `R(a,b)`: `naming="standard"` (Bravyi et
  al.), `"internal"` (matrix indices) or, for BB72 only, `"paper"`: the same code written as a = 1 + x + x⁻¹y³,
  b = 1 + y + x³y⁻¹, names L00…L55, R00…R55 read row by row in the figure. `hosts.bb72()` uses `"paper"`,
  `hosts.bb72("standard")` Bravyi's names.
  `coords(q)`, `index(side, a, b)`, `check_name(typ, r)`, `qubit_from_name(s)`, `std_matrices()`.
- `TricycleCode(G, a, b, c)`: three sectors I–III; names like `II(1,2,0)`. `coords(q)`, `index(s, g)`,
  `translation(t)`.
- `QuadcycleCode(G, a, b, c, d)`: six sectors I–VI; names like `IV(1,2,0)`. Same methods.

**Catalogue** (`embedfind.hosts`): `hosts.host(name)`, `hosts.names()`, `hosts.PUBLISHED[name]` ((n, k, d), or
(n, k, d_X, d_Z) for tricycle and quadcycle codes).

| family | names | functions |
|---|---|---|
| BB | `bb72` [[72,12,6]], `bb90` [[90,8,10]], `bb108` [[108,8,10]], `bb144` = gross [[144,12,12]], `bb98` [[98,6,12]], `bb288` [[288,12,18]] | `bb72()`, `gross()`, `bb144()`, `bb90()`, `bb108()`, `bb98()`, `bb288()`, `bb(name)` |
| toric colour (as BB) | `tcc6` [[72,4,8]], `tcc9` [[162,4,12]] | `tcc6()`, `tcc9()`, `tcc(L)` |
| BB, d = 8 | `cp70` [[70,6,8]] | `cp70()` |
| self-dual BB (H_X = H_Z) | `sd48a`–`sd48e` [[48,6,6]], `r381` [[78,6,8]], `sd66` [[66,6,8]], `sd80` [[80,10,8]], `sd96` [[96,12,8]] | `sd48(letter)`, `r381()`, `sd66()`, `sd80()`, `sd96()`, `sdbb(l, m, terms)` |
| tricycle | `tri27`, `tri36`, `tri81`, `tri114`, `tri48`, `tri84`, `tri108`, `tri108k12`, `tri108k15` | `tricycle(name)` |
| quadcycle | `q54` [[54,6,6]], `q72` [[72,6,8]] | `q54()`, `q72()`, `quadcycle(name)` |

Sources of the parameters: BB codes Bravyi et al. arXiv:2308.07915 (bb98: Wang & Mueller arXiv:2408.10001); tricycle
codes Menon et al. arXiv:2508.10714 and arXiv:2610.10731; quadcycle codes Menon et al. arXiv:2610.10731.

## Inner codes

`InnerCode`: `name`, `QX`, `QZ`, `LX`, `LZ`, `n`, `d`, `distances` (d_X, d_Z), `check` (`CheckSpec`), `labels`,
`coords`, `automorphisms`, `automorphisms_complete`, `full_lift`, `notes`, `multi(m)`, `generators()`, `save(path)`.

`CheckSpec(kind, verifiable, fold=None, pattern=None)`: `kind` is `"transversal_HXY"`, `"fold_HXY"`,
`"transversal_T"` or `"none"`.

**Catalogue** (`embedfind.inner_codes`):

| function | code | check |
|---|---|---|
| `steane()` | Steane [[7,1,3]] | transversal H_XY |
| `usc13()` = `usc(3)` | unrotated surface code [[13,1,3]] | fold-transversal H_XY |
| `usc(d)` | unrotated surface code [[d² + (d−1)², 1, d]]; `usc(4)` [[25,1,4]], `usc(5)` [[41,1,5]] | fold-transversal H_XY |
| `rsc9()` = `rsc(3)` | rotated surface code [[9,1,3]] | none |
| `rsc(d)` | rotated surface code [[d², 1, d]] | derived |
| `qrm15()` | quantum Reed-Muller [[15,1,3]] | transversal T |
| `cc19()` | 6.6.6 colour code [[19,1,5]] | transversal H_XY with a pattern |
| `by_name(name)` | the above by name (`usc25`, `usc41`, `rsc25`; aliases `steane7`, `cc666_19`) | |

**Your own inner code:**

- `InnerCode.from_matrices(QX, QZ, LX=None, LZ=None, *, d=None, name=None, labels=None, coords=None, check="auto",
  fold=None, pattern=None, automorphisms="auto", diagram=None, match_catalog=True)`;
- `InnerCode.from_supports(n, X, Z, LX=None, LZ=None, **kw)`: rows as lists of positions;
- `InnerCode.load(path)` / `q.save(path)`: `.json` (complete) or `.npz` (matrices, labels, coords; the rest derived
  again).

Validation raises `ValueError` with the computed numbers (non-binary entries, column counts, Q_X Q_Zᵀ ≠ 0, k ≠ 1,
invalid logicals, labels, coords, a given `d` that differs, a requested check that fails). Zero rows are dropped,
dependent rows kept (both noted in `notes`). Derived exactly:
- minimum-weight logicals (self-dual codes: Z̄ = X̄);
- distances (d_X, d_Z) by brute force (n ≤ 20) or SAT;
- the check: transversal H_XY with a pattern (self-dual codes), fold-transversal H_XY over an X↔Z automorphism, or
  transversal T, each verified; else `"none"`;
- automorphisms: exact if 2^rk Q_X + 2^rk Q_Z ≤ 2^17, else the pynauty Tanner-graph group
  (`automorphisms_complete=False`), at most 50 000 elements;
- name: given, the matched catalogue name, or `custom[[n,1,d]]-<hash>`.

`inner_codes.inner_isomorphism(A, B)`: a position map σ (σ[p] = position in B of position p of A) that maps the
stabilizers and logical classes of A onto those of B, identity first; None if none is found (above the exact limit
only the identity is tried, so None means "not matched").

## Symmetries

`embedfind.symmetry`:
- `Automorphism(perm, dual=False, label=None)`: `perm[i]` is the image of qubit i; `dual=True` exchanges X and Z
  checks. `order`, `fixed_points`, `cycles()`, `is_automorphism_of(code)`.
- `is_automorphism(perm, HX, HZ, dual=False)`: exact test.
- `host_group(code, source="auto")`: the host group used by the searches: `code.automorphisms`, else the BB affine
  family, the stored tricycle group, then the nauty Tanner-graph group. `source="nauty"` forces nauty; `"catalog"`
  never uses it.
- `nauty_group(code, dual=True, max_elements=20000, backend="auto") -> GroupResult(elements, generators, order,
  complete, source, note, stats)`; `nauty_generators(HX, HZ, dual=False)` (needs pynauty; networkx fallback).
- `instances(host, inner, m=1, *, group=None, reduce=True)`: the symmetric-ansatz instances of the SAT sweep.
- `close_group(gens, n, max_elements)`, `group_generators(auts)`, `nondual_conjugacy_classes(auts)`, `cycles_of`,
  `cycle_type`, `perm_order`, `compose`, `inverse`.

## Figures and text

`embedfind.plot` (needs matplotlib):
- `plot_embedding(emb, ax=None, layout=None, names=True, checks=True, logicals=True, title=None, legend=True,
  diagram=True, logicals_copy=0, stabilizers_x=(), stabilizers_z=(), detectors_x=(), detectors_z=())` → Figure. BB hosts on the torus, tricycle and quadcycle hosts as sector panels, other
  hosts on a grid; code qubits in the copy colour with a black outline, \|0⟩ grey, \|+⟩ orange, Bell pairs "k", GHZ
  triples "Gk"; target X̄ red, Z̄ green (filled), of the copy `logicals_copy` (0-based; default copy 1); a diagram of
  the embedded code per copy.
  `stabilizers_x`, `stabilizers_z`: host checks to show (row indices of H_X, H_Z); the j-th X check is a red dot "j" on
  every qubit it acts on (Z checks blue; on BB hosts also on the check's position), named in the legend.
  `detectors_x`, `detectors_z`: `Detector`s (or `(label, qubits)` pairs) to show as labelled badges ("D1", "S1") on
  their qubits, orange for X-type, teal for Z-type. Same as `emb.plot(...)`.
- `logicals_text(emb, title=None, label="")`: the target X̄, Z̄ of every copy by host qubit names.
- `host_layout(host)`: qubit positions used by the figures.

## Stim export

`embedfind.circuits.export_stim(emb, basis="Z", p=1e-3, noisy_prep=True, detectors="checks+spectators")` →
`stim.Circuit`: the escape-round model (noiseless code block, noisy outside preparation, depolarizing noise p, one
ideal measurement round of all host checks, spectator detectors in `"checks+spectators"`, one observable per target).
A model circuit for decoding and distance checks, not a hardware schedule.

## Command line, GUI and jobs

```
python -m embedfind verify FILE.json [--distance d] [--detectors MODEL] [--stim]
python -m embedfind plot FILE.json --out fig.pdf
python -m embedfind search --config job.json --out DIR
python -m embedfind run-job DIR
```

- GUI: `tools/run_gui.sh` (Streamlit, local only: 127.0.0.1, no usage statistics). `embedfind.gui.forms` builds job
  specs without importing streamlit.
- `embedfind.jobs`: `new_job(spec, root=None)`, `launch(dir)` (own process group, CPU limit), `poll(dir)`,
  `stop(dir)`, `list_jobs(root)`, `jobs_root()` (`$EMBEDFIND_JOBS`, default `~/.embedfind/jobs`). A finished job folder
  holds `result.json`, `embedding.json`, the figure, `logicals.txt` and `escape_X.stim`, `escape_Z.stim`.

## Lower-level pieces

Used by `find_embedding`; available for experiments.

- `embedfind.sat`: `build_model(host, inner, m=1, *, d=3, detectors, readouts, r="complete", placement, region,
  resources, max_zero_fixed, sym, ghz_slots, fix_roles, fix_pairs)`, `sat_attempt(...)`, `sat_sweep(host, inner, m,
  insts=None, *, per_instance_cpu=300, total_cpu=600, max_instances=None, **kw)`; `sat.model.r_complete(n, d)`;
  `sat.lazy.lazy_solve(model, d, solver, cpu_limit)`.
- `embedfind.anneal`: `anneal(host, inner, m=1, *, placement, init, grow, group, detectors, cpu_seconds=60, seed,
  distance, max_zero_fixed, spectator_stage=True, use_dual_map=True, restart_from, targeted, ...)`, `Evaluator`,
  `cost_of`; `anneal.run.DEFAULTS`; `anneal.symplace.sym_placement`, `dual_tools(host, inner)`, `dual_map(emb, g, tau)`
  (the X↔Z image of an embedding; swaps f_X and f_Z).
- `embedfind.isolate.run_isolated(func, *args, cpu_seconds, progress=None, ...) -> IsolatedResult(status, value,
  cpu_seconds, returncode, log, error)`: runs a function in a child process under a hard CPU limit; status `"ok"`,
  `"error"`, `"cpu_limit"`, `"wall_limit"` or `"killed"`.
- `embedfind.gf2`: GF(2) linear algebra (`rank`, `nullspace`, `in_span`, `inv`, ...).
