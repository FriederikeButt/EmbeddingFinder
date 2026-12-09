# Getting started

A short tour: find an embedding, read it, save it, change the question, use your own codes. Every code block runs as
it is and prints the output below it. Setup: see the [README](../README.md#setup).

## 1. A first search

One Steane code [[7,1,3]] in the bivariate bicycle code BB72 [[72,12,6]]:

```python
from embedfind import Budget, find_embedding, hosts, inner_codes, verify

host = hosts.bb72()
inner = inner_codes.steane()

res = find_embedding(host, inner, budget=Budget(cpu_seconds=60))
print(res.status)
```

```
found
```

`res.status` is `"found"` or `"not_found_within_budget"`.

## 2. Reading the result

```python
emb = res.embedding
print(emb)
print(emb.qubit_names(emb.copies[0]))      # host qubit of inner position 0, 1, ..., 6
```

```
Embedding(steane x 1 in bb72: code 7, |0> 31, |+> 32, Bell 1, GHZx 0, GHZz 0)
['R40', 'R52', 'L01', 'R25', 'R21', 'R35', 'L23']
```

The search already verified the embedding (`res.report`). `verify` does it again from scratch, for any embedding:

```python
rep = verify(emb)
print(rep.ok)
print(rep.escape)                          # per detector model: (Z errors, X errors)
print(rep.spectators["f_X"], rep.spectators["f_Z"])
```

```
True
{'checks': (1, 1), 'checks+readouts': (1, 1), 'checks+spectators': (3, 3)}
7 4
```

- `ok`: all checks pass, and the escape distance in the default model is at least 3.
- `"checks+spectators": (3, 3)`: with the host checks and the fixed spectator logicals measured, every undetected
  error that flips the target has weight ≥ 3.
- `"checks": (1, 1)`: with the host checks alone, a single error can flip the target unnoticed; measuring the
  spectators catches it. (`"checks+readouts"` equals `"checks"` here: there are no extra readouts.)
- `f_X = 7, f_Z = 4`: of BB72's other 11 logical qubits, 7 are fixed in |+̄⟩ and 4 in |0̄⟩.

A figure (needs matplotlib) and the target logicals as text:

```python
from embedfind.plot import logicals_text

fig = emb.plot()
fig.savefig("steane_in_bb72.svg")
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

![Steane code in BB72](img/steane_in_bb72.svg)

Left: the 72 host qubits on the torus (L and R blocks); code qubits light blue with a black outline, |0⟩ light grey,
|+⟩ light orange, the Bell pair split |+⟩ / |0⟩ and marked "1" on both qubits, target X̄ red, Z̄ green (a qubit on
both: split). Right: the Steane code with the host qubit of each position.

## 3. Save, load and check a file

```python
emb.save("steane_in_bb72.json", report=rep)

from embedfind import Embedding
again = Embedding.load("steane_in_bb72.json")
print(verify(again).ok)
```

```
True
```

`verify` recomputes everything and trusts nothing in the file. The fields: [FILE_FORMAT.md](FILE_FORMAT.md). From a
terminal: `PYTHONPATH=src python3 -m embedfind verify steane_in_bb72.json`.

## 4. Asking a different question

| you want | option of `find_embedding` |
|---|---|
| several copies | `copies=2` |
| a higher escape distance (at most the inner distance) | `distance=4` |
| only some roles, or limits on Bell pairs / GHZ triples | `resources=Resources(roles=..., max_bell=..., bell_candidates="local")` |
| at most K spectators in \|0̄⟩ (K = 0: all in \|+̄⟩) | `spectators=SpectatorRule(max_zero_fixed=K)` |
| escape distance with host checks only | `detectors="checks"` |
| fixed code qubits (search only the roles) | `placement=[[q0, q1, ..., q6]]` |
| more time | `budget=Budget(cpu_seconds=600)` |
| another random start | `seed=1` |

At most 2 spectators in |0̄⟩:

```python
from embedfind import SpectatorRule

res = find_embedding(host, inner, spectators=SpectatorRule(max_zero_fixed=2), budget=Budget(cpu_seconds=60))
print(res.status, res.report.spectators["f_Z"])
```

```
found 2
```

When nothing is found, every attempt is listed with its restrictions:

```python
res = find_embedding(host, inner, copies=2, budget=Budget(cpu_seconds=10), seed=1)
print(res.status)
for a in res.attempts:
    print(a.method, a.outcome, a.restrictions)
```

```
not_found_within_budget
anneal anneal_stop ['annealing (heuristic)']
sat-sweep timeout ['at most 2 ghz_z triples (question allows 19)', 'at most 2 ghz_x triples (question allows 19)', 'symmetric ansatz (g252)']
```

Try a larger budget or another seed. `find_embedding(..., init=res.best_state)` continues from the best annealing
state.

## 5. Other hosts

```python
print(hosts.names())
```

```
['bb72', 'bb90', 'bb108', 'bb144', 'bb98', 'bb288', 'tcc6', 'tcc9', 'cp70', 'r381', 'sd66', 'sd80', 'sd96', 'sd48a', 'sd48b', 'sd48c', 'sd48d', 'sd48e', 'tri27', 'tri36', 'tri81', 'tri114', 'tri48', 'tri84', 'tri108', 'tri108k12', 'tri108k15', 'q54', 'q72']
```

`hosts.host(name)` returns any of them; `hosts.PUBLISHED[name]` gives (n, k, d). Harder questions (several copies,
all spectators |+̄⟩, d_t ≥ 4) can take minutes to hours.

## 6. Your own codes

**Inner code**: any CSS code with one logical qubit, from its check supports. Distances, logicals, a fault-tolerant
check and the automorphisms are derived exactly:

```python
from embedfind import InnerCode

shor = InnerCode.from_supports(9, X=[[0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8]],
                                  Z=[[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]])
print(shor.name, shor.distances, shor.check.kind)
print("\n".join(shor.notes))
```

```
custom[[9,1,3]]-4da7d0fc (3, 3) none
distances (d_X, d_Z) = (3, 3) by brute force
logicals derived: X̄ minimum weight 3, Z̄ minimum weight 3
check: none found (transversal_HXY: not self-dual (rs Q_X != rs Q_Z); fold_HXY: none of 0 candidate folds verified; transversal_T: X-stabilizer weights mod 8 [0, 6], logical-coset weights mod 8 [1, 3])
automorphisms: exact finder, 1296 elements (complete)
```

**Host code**: any pair of commuting check matrices:

```python
from embedfind import Code
my_host = Code(HX, HZ, name="my_host")     # HX, HZ: 0/1 numpy arrays with n columns
```

Figures then use a generic grid; symmetric search methods need `pynauty`.

## Next

[USING_RESULTS.md](USING_RESULTS.md) (what to do with an embedding) · [GUI.md](GUI.md) ·
[CONCEPTS.md](CONCEPTS.md) · [FUNCTION_REFERENCE.md](FUNCTION_REFERENCE.md) · [examples/](../examples/)
