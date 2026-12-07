# The embedding file (`embedding.json`)

One file holds one embedding: which host qubits hold the inner code, the state of every other host qubit, and
optionally the verification report. It is plain JSON (schema `embedfind.embedding/2`) and starts with a short
`_readme` block.

```python
from embedfind import Embedding, verify
emb = Embedding.load("embedding.json")     # rebuilds host and inner code, checks the host fingerprint
print(verify(emb).ok)                      # recomputes everything; trusts nothing in the file
```

## The fields at a glance

Example: one Steane code [[7,1,3]] in BB72 [[72,12,6]] (lists shortened):

```
"schema":    "embedfind.embedding/2"
"distance":  3                                        required escape distance d_t
"detectors": "checks+spectators"                      detector model that d_t refers to
"host":      {"type": "bb", "l": 6, "m": 6, "A": [[3,0],[0,1],[0,2]], "B": [[0,3],[1,0],[2,0]], "name": "bb72", "naming": "paper", "sha256": "f0f0..."}
"inner":     {"name": "steane", "QX": [[1,0,1,0,1,0,1], ...], "QZ": ..., "LX": [1,1,1,1,1,1,1], "LZ": ..., "d": 3, ...}
"copies":    [[10, 2, 64, 23, 21, 17, 50]]            copy 1: inner position 0 is on host qubit 10, position 1 on 2, ...
"zero":      [0, 3, 9, 14, ...]                       host qubits in |0⟩ (31)
"plus":      [1, 4, 5, 6, ...]                        host qubits in |+⟩ (32)
"bell":      [[51, 53]]                               Bell pairs
"ghz_x":     []                                       X-type GHZ triples
"ghz_z":     []                                       Z-type GHZ triples
"readouts":  {"x": [], "z": []}                       extra measured operators (usually none)
"meta":      {"method": "anneal", "seed": 0, ...}     how it was found
"names":     {"copies": [["R40", "R52", "L01", "R25", "R21", "R35", "L23"]], "zero": ["R54", ...], ...}
"targets":   {"x": [[...]], "z": [[...]]}             (if saved) target logical operators
"report_summary": {"escape": {"checks": [1, 1], "checks+readouts": [1, 1], "checks+spectators": [3, 3]},
                   "f_X": 7, "f_Z": 4, "ok": true, "distance": 3, ...}
"report":    { ... }                                  (if saved) the full verification report
```

## Qubit numbers and names

- **Host qubits** 0 … n − 1: qubit j is column j of H_X and H_Z.
- **Inner positions** 0 … n_Q − 1: position i is column i of `inner.QX`, `inner.QZ`. `inner.labels` are display
  labels (Steane: 1 … 7).
- **`names`** repeats the role lists (and `targets`) with the qubit names used in figures: `L01`, `R23` for BB codes
  (see `naming` below),
  `II(0,1,0)` for tricycle and quadcycle codes, `q5` for hosts given by matrices. For reading only; loading uses the
  numbers.

## `host`: the host code

| `type` | fields | meaning |
|---|---|---|
| `"bb"` | `l`, `m`, `A`, `B`, `naming` | bivariate bicycle code over Z_l × Z_m; `A`, `B` list monomials x^a y^b as [a, b] (BB72: A = x³ + y + y² is `[[3,0],[0,1],[0,2]]`); H_X = [A \| B], H_Z = [Bᵀ \| Aᵀ]. `naming`: qubit names, `"standard"` (Bravyi et al.) or, for BB72 by default, `"paper"` (the same code written as a = 1 + x + x⁻¹y³, b = 1 + y + x³y⁻¹) |
| `"tricycle"` | `G`, `a`, `b`, `c` | tricycle code over Z_l × Z_m × Z_n, `G` = [l, m, n]; `a`, `b`, `c` list elements [i, j, k] (x^i y^j z^k) |
| `"quadcycle"` | `G`, `a`, `b`, `c`, `d` | quadcycle code, same conventions |
| `"matrices"` | `HX`, `HZ` | any CSS code, as 0/1 rows |

`name` is the catalogue name. `sha256` fingerprints H_X and H_Z; loading refuses the file if it does not match.

## `inner`: the inner code

| field | meaning |
|---|---|
| `name` | catalogue name (`steane`, `usc13`, …) or `custom[[n,1,d]]-<hash>` |
| `QX`, `QZ` | check matrices: rows = checks, columns = positions |
| `LX`, `LZ` | logical X̄ and Z̄ over the positions |
| `d` | distance |
| `check` | the inner code's fault-tolerant check (e.g. `transversal_HXY`), tested as `c2` |
| `labels`, `diagram`, `coords` | display only |
| `full_lift`, `distances`, `automorphisms_complete` | internal data (see `help(InnerCode)`) |

## The roles of the host qubits

| field | meaning |
|---|---|
| `copies` | one list per copy; entry i is the host qubit holding position i |
| `zero` | qubits in \|0⟩ |
| `plus` | qubits in \|+⟩ |
| `bell` | pairs [a, b] in (\|00⟩ + \|11⟩)/√2 |
| `ghz_x` | triples [a, b, c] in (\|+++⟩ + \|−−−⟩)/√2 |
| `ghz_z` | triples [a, b, c] in (\|000⟩ + \|111⟩)/√2 |
| `readouts` | extra measured operators (`x`, `z`: lists of host qubits); used only by the model `"checks+readouts"` |

Every host qubit appears exactly once in `copies`, `zero`, `plus`, `bell`, `ghz_x`, `ghz_z`.

## `distance` and `detectors`

`distance` is the required escape distance d_t (3, 4 or 5); `detectors` is the detector model it refers to:
`"checks+spectators"` (default), `"checks"` or `"checks+readouts"`. See
[CONCEPTS.md](CONCEPTS.md#detectors-and-detector-models).

## `targets` (optional)

Target logicals per copy, as lists of host qubits: `x[t]` is X̄ of copy t+1, `z[t]` is Z̄. The stored representative
has the fewest code qubits, then the lowest weight. Loading checks them.

## `report_summary` (optional)

| field | meaning |
|---|---|
| `escape` | per detector model, **(Z errors, X errors)**: the smallest weight of an undetected error that flips a target; `null` = larger than 8 |
| `f_X`, `f_Z` | number of host logicals fixed in \|+̄⟩ and in \|0̄⟩ (the spectators) |
| `ok` | all checks pass and the escape distance in the model `detectors` is at least `distance` |
| `distance`, `detectors` | d_t and the model used for `ok` |
| `embedfind_version` | version that wrote the file |

## `report` (optional): the full verification report

| field | meaning |
|---|---|
| `ok` | as in `report_summary` |
| `partition_ok` | every host qubit has exactly one role |
| `c1` | target logicals exist for every copy (`x_exists`, `z_exists`), pair as X̄_t·Z̄_u = δ_tu (`pairing_delta`), are not stabilizers (`not_stabilizer`) |
| `c2` | the inner code's check works (`kind`, `verified`, the images of X̄ and Z̄) |
| `c3_strict` | an extra condition for some inner codes; `null` if not applicable |
| `dims` | group sizes per side: `dim_DX` (independent host-check detectors), `dim_FX` (plus fixed spectator logicals), `dim_DX_S`, `dim_DX_copy` (those on the code region / on each copy), `stab_rank_X` (rank of the inner X checks), `preserved_X`, `gen_ok_X` (inner X checks reproduced by detectors), `enum_consistent_*` (internal cross-check) |
| `escape` | per detector model, (Z errors, X errors) |
| `escape_per_target` | the same per copy, in the model `model`; `escape` is the minimum over the copies |
| `witnesses` | per model, a smallest harmful error: `Z_errors`, `X_errors` as lists of host qubits; `reps_x`, `reps_z` = the target representatives used |
| `spectators` | `k_host`, `targets` (= copies), `f_X`, `f_Z`, `other` (host logicals left free), `needs_sign_readout` (f_Z > 0), `spectator_escape` (per model, the smallest undetected error that flips a spectator; `"n/a"` when the spectators are measured), `S2_ok` (that is at least the target escape distance) |
| `identities` | `sum_rule` (f_X + f_Z = k − copies), `detector_identity` (a counting identity for dim D_X − dim D_Z), `a_X`, `a_Z` (numbers of outside stabilizers) |
| `harm_counts` | per model and error type, the number of distinct harmful errors of each weight; zero below the escape distance |
| `stim_crosscheck` | result of the stim check, if run |
| `notes` | remarks, e.g. where a value is a lower bound |
| `model`, `distance`, `inner_distance` | detector model and d_t used for `ok`; inner code distance |
| `seconds` | time of the verification |

## `meta`

How the embedding was found: `method` (`sat`, `sat-sym`, `anneal`), `seed`, `solver` and details of the run. Not
needed to use the embedding.

## Writing a file yourself

Easiest in Python: build an `Embedding` and call `emb.save(path, report=verify(emb))`. A file from another tool
needs `schema`, `host`, `inner`, `copies` and the role lists. The `inner` block must be complete: copy it from any
file with the same inner code, or write it with `InnerCode.save`. Check the file with `verify` or the GUI tab
"Verify embedding".
