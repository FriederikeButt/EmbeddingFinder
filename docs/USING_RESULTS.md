# Using your results

What a found embedding gives you and what to do with it. All examples use the Steane code in BB72; every code block
runs as it is and prints the output below it.

```python
from embedfind import find_embedding, hosts, inner_codes

result = find_embedding(hosts.bb72(), inner_codes.steane())
emb = result.embedding
rep = result.report
```

Contents: [1. The recipe](#1-the-recipe-which-qubit-does-what) · [2. Qubit names](#2-qubit-names) ·
[3. Is it good?](#3-is-it-good-the-report) · [4. The moved logical qubit](#4-the-moved-logical-qubit) ·
[5. A figure](#5-a-figure) · [6. Save and share](#6-save-and-share) ·
[7. A stim circuit](#7-a-stim-circuit-for-simulations) · [8. Detectors](#8-which-measurements-detect-errors) ·
[9. Results from the GUI](#9-results-from-the-gui)

## 1. The recipe: which qubit does what

```python
print("inner code:", emb.copies[0])
print("|0>:", emb.zero)
print("|+>:", emb.plus)
print("Bell pairs:", emb.bell)
print("GHZ triples:", emb.ghz_x, emb.ghz_z)
```

```
inner code: (10, 2, 64, 23, 21, 17, 50)
|0>: (0, 3, 9, 14, 15, 16, 19, 20, 22, 25, 27, 28, 29, 33, 34, 35, 36, 39, 40, 41, 42, 46, 47, 48, 49, 52, 54, 55, 58, 59, 63)
|+>: (1, 4, 5, 6, 7, 8, 11, 12, 13, 18, 24, 26, 30, 31, 32, 37, 38, 43, 44, 45, 56, 57, 60, 61, 62, 65, 66, 67, 68, 69, 70, 71)
Bell pairs: ((51, 53),)
GHZ triples: () ()
```

- `emb.copies[0]` is the first copy: inner qubit 0 sits on host qubit 10, inner qubit 1 on host qubit 2, and so on.
- `emb.zero`, `emb.plus`: host qubits prepared in |0⟩ and |+⟩.
- `emb.bell`: pairs prepared in (|00⟩ + |11⟩)/√2; `emb.ghz_x`, `emb.ghz_z`: GHZ triples.

Every host qubit appears exactly once. Counts per role:

```python
print(emb.counts())
```

```
{'code': 7, 'per_copy': [7], 'zero': 31, 'plus': 32, 'pairs': 1, 'ghzX': 0, 'ghzZ': 0, 'n': 72}
```

## 2. Qubit names

The names used in figures (BB72: `L01` is qubit (0, 1) of the left block, `R23` of the right block; in the figure
they read row by row):

```python
print(emb.qubit_names(emb.copies[0]))
```

```
['R40', 'R52', 'L01', 'R25', 'R21', 'R35', 'L23']
```

## 3. Is it good? The report

`result.report` is the exact check; `verify(emb)` redoes it at any time.

```python
print(rep.ok)
print(rep.escape)
print("spectators: |+> %d, |0> %d" % (rep.spectators["f_X"], rep.spectators["f_Z"]))
```

```
True
{'checks': (1, 1), 'checks+readouts': (1, 1), 'checks+spectators': (3, 3)}
spectators: |+> 7, |0> 4
```

- `ok`: the inner code is moved correctly and the escape distance reaches the goal (3 by default).
- `escape`: **(Z errors, X errors)** for each choice of what is measured:
  - `"checks"`: host checks only. Here a single error can flip the logical qubit unnoticed.
  - `"checks+spectators"` (the default goal): host checks plus the host's other logical qubits, whose values the
    preparation fixes. Here every undetected harmful error has weight ≥ 3.
  - `"checks+readouts"`: host checks plus extra measurements you give (none here).
- BB72 has 12 logical qubits: one carries the target, 7 spectators end in |+̄⟩ and 4 in |0̄⟩. For all in |+̄⟩:
  `find_embedding(..., spectators=SpectatorRule(max_zero_fixed=0))`.

| more in the report | |
|---|---|
| `rep.escape_per_target` | escape distance per copy |
| `rep.harm_counts` | number of harmful errors of weight 1, 2, 3 |
| `rep.witnesses` | one smallest harmful error, as host qubits |
| `rep.to_dict()` | everything as a dictionary |

## 4. The moved logical qubit

The target logicals as host qubits:

```python
xs, zs, _ = emb.targets()
print("X-bar on", xs[0])
print("Z-bar on", zs[0])
```

```
X-bar on [2, 4, 13, 17, 23, 26, 44, 60, 70, 71]
Z-bar on [3, 10, 16, 20, 21, 22, 23, 36, 41, 58]
```

and by name:

```python
from embedfind.plot import logicals_text
print(logicals_text(emb))
```

```
Target logical operators

Representative: among all extensions of the inner-code X-bar, Z-bar by host checks and the outside state, the fewest
code qubits, then the lowest weight. Any product with host stabilizers gives an equivalent operator.

1 x steane in bb72
  copy 1  X-bar (weight 10): R52 R50 R33 R35 R25 R12 L33 L05 L51 L50
  copy 1  Z-bar (weight 10): R51 R40 R30 R22 R21 R20 R25 L45 L40 L11
```

## 5. A figure

```python
fig = emb.plot()
fig.savefig("steane_in_bb72.png", dpi=200)
```

Code qubits in the copy colour with a black outline, |0⟩ grey, |+⟩ orange, Bell pair k marked "k", target X̄ red and
Z̄ green; below, the
Steane code with the host qubit of each position. Options: `help(emb.plot)`.

## 6. Save and share

```python
emb.save("steane_in_bb72.json", report=rep)
```

With embedfind (`verify` recomputes everything and trusts nothing in the file):

```python
from embedfind import Embedding, verify
again = Embedding.load("steane_in_bb72.json")
print(verify(again).ok)
```

```
True
```

Without embedfind, with any JSON reader:

```python
import json
data = json.load(open("steane_in_bb72.json"))
print(data["copies"][0])
print(len(data["zero"]), len(data["plus"]), data["bell"])
print(data["report_summary"]["escape"])
```

```
[10, 2, 64, 23, 21, 17, 50]
31 32 [[51, 53]]
{'checks': [1, 1], 'checks+readouts': [1, 1], 'checks+spectators': [3, 3]}
```

The fields: [FILE_FORMAT.md](FILE_FORMAT.md).

## 7. A stim circuit for simulations

`export_stim` writes the check as a [stim](https://github.com/quantumlib/Stim) circuit: inner code in place, noisy
preparation of the other qubits, one round of noise, one perfect round of host checks (and spectators), one
observable per target. A model for decoding and distance checks, not a hardware schedule.

```python
from embedfind.circuits import export_stim
circuit = export_stim(emb, basis="Z", p=1e-3)       # basis "Z": observable = target Z-bar (catches X errors)
print(circuit.num_qubits, circuit.num_detectors, circuit.num_observables)
circuit.to_file("steane_in_bb72_Z.stim")
```

```
72 7 1
```

## 8. Which measurements detect errors

`detectors(emb, side)` lists a basis of the detectors. X-type detectors catch Z errors, Z-type catch X errors:

```python
from embedfind import detectors
for d in detectors(emb, "X")[:3]:
    print(d.describe(emb.host))
```

```
D1 (weight 20) = X51·X50·X43·X33·X20; on R52 R50 R55 R44 R43 R34 R33 R21 R25 R12 R02 L44 L43 L33 L13 L01 L00 L53 L51 L50
S1 (weight 6), fixed spectator logical; on L34 L32 L05 L04 L03 L00
S2 (weight 6), fixed spectator logical; on L22 L20 L54 L53 L52 L51
```

`D…` are products of host checks (named), `S…` are spectator logicals with a fixed value.

## 9. Results from the GUI

Each GUI search is saved in `~/.embedfind/jobs/<date>-<time>-search/` ([GUI.md](GUI.md#where-the-files-are)):

| file | what it is |
|---|---|
| `embedding.json` | the embedding with its report; `Embedding.load(...)` |
| `figure.svg`, `figure.pdf`, `figure.png` | the figure |
| `logicals.txt` | the target logicals by qubit name |
| `result.json` | status, all search attempts, the full report |
| `escape_X.stim`, `escape_Z.stim` | the circuits of section 7 |
| `best_state.json` | only if nothing was found: the best annealing state (not checked) |
