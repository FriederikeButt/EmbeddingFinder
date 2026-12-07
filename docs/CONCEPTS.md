# Concepts and definitions

## In plain words

| word | meaning |
|---|---|
| host | the large code block you move into, e.g. BB72 [[72,12,6]] |
| inner code | the small code you move, with one logical qubit, e.g. the Steane code [[7,1,3]] |
| embedding | where the inner code sits on the host qubits, and which state every other host qubit starts in |
| role | the starting state of a host qubit outside the inner code: \|0⟩, \|+⟩, half of a Bell pair, part of a GHZ triple |
| target logical | the inner code's logical qubit, now seen as a logical qubit of the host |
| detector | a measurement whose result the preparation fixes; a different result means an error happened |
| detector model | which measurements you count as detectors: host checks only, or host checks plus spectators |
| spectator | one of the host's other logical qubits; the preparation leaves it in \|0̄⟩ or \|+̄⟩ |
| escape distance | the smallest number of qubits an error must touch to flip the target logical without being detected; written (Z errors, X errors) |
| d_t | the escape distance you ask for (usually 3) |
| found / not found within budget | the search either returns a checked embedding, or ran out of time; it never claims that none exists |

## Exact definitions

You do not need these to use embedfind. All linear algebra is over GF(2); vectors over the host qubits are 0/1
vectors or their supports.

Contents: [Host and inner code](#host-and-inner-code) · [Roles](#roles-of-the-other-host-qubits) ·
[Target logicals](#target-logicals) · [Inner check](#the-inner-codes-check) · [Detectors](#detectors-and-detector-models) ·
[Escape distance](#escape-distance) · [Spectators](#spectators)

---

## Host and inner code

- **Host code** H: a CSS code [[n, k]] with check matrices H_X, H_Z (`hosts.bb72()`, or `Code(HX, HZ)`).
- **Inner code** Q: a CSS code [[n_Q, 1, d_Q]] with checks Q_X, Q_Z and logicals X̄, Z̄; its qubits are
  **positions** 0 … n_Q − 1.
- **Copies** m: copy c occupies host qubits `copies[c][0], …, copies[c][n_Q − 1]`, in position order. The union of
  all copies is the **code region** S.

An **embedding** is a choice of the copies plus a role for every other host qubit such that the conditions below
hold.

## Roles of the other host qubits

Every host qubit outside the code region S (the host qubits that hold the copies of the inner code) gets exactly one
role; `Resources` says which roles a search may use.

| role | name in code | state | stabilizers |
|---|---|---|---|
| \|0⟩ | `zero` | \|0⟩ | Z |
| \|+⟩ | `plus` | \|+⟩ | X |
| Bell pair | `bell` | (\|00⟩ + \|11⟩)/√2 | X_aX_b, Z_aZ_b |
| X-type GHZ triple | `ghz_x` | (\|+++⟩ + \|−−−⟩)/√2 | X_aX_b, X_bX_c, Z_aZ_bZ_c |
| Z-type GHZ triple | `ghz_z` | (\|000⟩ + \|111⟩)/√2 | Z_aZ_b, Z_bZ_c, X_aX_bX_c |

**Outside rows.** An X-type operator v acts trivially on the outside state iff R_X v = 0, where R_X has a row e_i for
every |0⟩ qubit i, e_a + e_b for every Bell pair, e_a + e_b + e_c for every X-type GHZ triple (its Z_aZ_bZ_c), and
e_a + e_b, e_b + e_c for every Z-type GHZ triple. R_Z is the mirror image.

## Target logicals

For each copy t the embedding must have **target logicals** X̄_t, Z̄_t: host operators that

1. commute with all host checks of the other type (X̄_t: H_Z X̄_t = 0),
2. act trivially on the outside state (R_X X̄_t = 0),
3. restrict on the code region to the inner logical of copy t, up to inner stabilizers,
4. pair as X̄_t · Z̄_u = δ_tu, and
5. are not host stabilizers.

`verify` reports these as `c1`. `Embedding.targets()` picks the representative with the fewest code qubits, then the
lowest weight.

## The inner code's check

Each inner code has a fault-tolerant check, stored in `inner.check` (independent of the host):

| `check.kind` | the check | inner codes |
|---|---|---|
| `"transversal_HXY"` | H_XY on every qubit (on some qubits its conjugate, given by `pattern`) acts as the logical H_XY | Steane, [[19,1,5]] colour code |
| `"fold_HXY"` | S on the fixed points of an X↔Z fold and CZ on mirrored pairs act as the logical H_XY | unrotated surface codes |
| `"transversal_T"` | T on every qubit acts as a logical T gate | [[15,1,3]] |
| `"none"` | no check found | e.g. Shor code, rotated surface codes |

`verify` tests it exactly as `c2`: stabilizers map to stabilizers and the logicals map as stated. For `"none"`,
`c2.ok` is `None` and the embedding can still pass. For `"fold_HXY"`, the GHZ ancilla of the measurement is not
checked (a circuit-level matter).

## Detectors and detector models

After the preparation, measure every host check once. A product of host X checks is a **detector** if its outcome is
deterministic: it acts trivially on the outside state and its restriction to S is an inner X stabilizer. The
detectors form the group D_X (mirror: D_Z). A detector that fires reveals an error.

What counts as detected is chosen by the **detector model**:

| model | detects Z errors with | in words |
|---|---|---|
| `"checks"` | D_X | host checks only |
| `"checks+readouts"` | D_X + given readouts | host checks plus extra measured operators (`readouts_x`) |
| `"checks+spectators"` (default) | F_X | host checks plus the fixed spectator logicals (see below) |

F_X is the **fixed group**: all X-type operators that commute with H_Z, act trivially on the outside state and
restrict to an inner X stabilizer on S. It contains D_X and, in addition, the host logicals fixed by the
preparation (the spectators). In the model `"checks+spectators"` their values are assumed to be measured as well.
X errors are detected by the mirror groups (D_Z, F_Z).

`detectors(emb, side, model)` lists a basis of these groups.

## Escape distance

Model (code level, no circuit):

1. a Pauli error e acts on the host qubits after preparation;
2. one ideal round of host-check measurements follows (plus the spectators in `"checks+spectators"`);
3. e is **harmful** if no detector fires and e flips a target logical.

The escape distance is the smallest weight of a harmful error. Details:

- With several copies, it is the smallest value over the copies.
- If a target logical has several representatives that act differently on undetected errors (possible in the
  model `"checks"`), the best representative is used.
- Z errors on |0⟩ qubits and X errors on |+⟩ qubits act trivially and are not counted.
- A preparation fault of a Bell pair or GHZ triple counts as weight ≤ 1 (equivalent to a single-qubit error up to
  the pair's or triple's stabilizers).
- Measurement errors, hook errors and real circuits are not part of this model; `circuits.export_stim` writes it as
  a stim circuit.
- Values are exact (SAT and enumeration). A value larger than `wmax` (default 8) is reported as `None`.

**Order.** Z errors and X errors are detected separately, so each has its own escape distance. Everywhere in
embedfind an escape pair is written **(Z errors, X errors)**.

**Required escape distance d_t** (`distance=`): the escape distance the embedding must reach in the chosen model,
3 ≤ d_t ≤ min(d_Q, 5) for a search, 2 ≤ d_t ≤ min(d_Q, 5) for `verify`.

**Harm counts.** `verify` also counts the distinct harmful errors of each weight w ≤ min(d_t, 4) (`harm_counts`).
An embedding with escape d has zero harmful errors below weight d.

## Spectators

The host has k logical qubits; m of them carry the targets. The preparation fixes the others:

- f_X host logicals are fixed in an X eigenstate: **|+̄⟩ spectators**, f_X = dim F_X − dim D_X;
- f_Z host logicals are fixed in a Z eigenstate: **|0̄⟩ spectators**, f_Z = dim F_Z − dim D_Z;
- f_X + f_Z = k − m (the **sum rule**, checked by `verify`).

`SpectatorRule(max_zero_fixed=K)` asks for f_Z ≤ K; `K = 0` means all spectators in |+̄⟩. The report flags
`needs_sign_readout = (f_Z > 0)`; what that means for a protocol is a circuit-level question outside embedfind.

**Spectator escape** (reported per model): the minimum weight of an undetected error that flips a spectator.
`S2_ok` says whether it is at least the target escape distance.
