# embedfind

embedfind finds ways to move a small quantum error-correcting code into a larger one, and checks them.

You choose two codes:

- a **host**: a large code block, for example the bivariate bicycle code [[72,12,6]];
- an **inner code**: a small code with one logical qubit, for example the Steane code [[7,1,3]].

embedfind then looks for a way to put the inner code on a few of the host's qubits and to prepare every other host
qubit in a simple state: |0⟩, |+⟩, a Bell pair or a GHZ triple. Such a choice is an **embedding** if it meets two
conditions:

1. **The logical qubit carries over.** The inner code's logical X̄ and Z̄ extend to logical operators of the host
   that act trivially on the prepared qubits. After one round of host checks, the inner logical qubit is a logical
   qubit of the host (the *target*).
2. **Small errors are caught.** Every error that would flip the target without being detected acts on at least d_t
   qubits, where d_t is the required **escape distance**. With d_t = 3, every such error on one or two qubits is
   caught.

embedfind checks both exactly, from scratch, for every embedding it returns. In the report they are `c1` and
`escape` (definitions: [docs/CONCEPTS.md](docs/CONCEPTS.md)).

## Setup

Python 3.9 or newer with `numpy` and `python-sat`. Optional: `matplotlib` (figures), `stim` (circuits), `streamlit`
(GUI), `pynauty` (symmetries of your own hosts), a `kissat` binary (faster; found on `PATH`, at `~/.embedfind/kissat`
or via `$EMBEDFIND_KISSAT`).

embedfind is not installed as a package. Add it to the path at the top of your script:

```python
import sys
sys.path.insert(0, "/path/to/embedfind/src")
```

or run from the `embedfind` folder with `PYTHONPATH=src python3 my_script.py`.

## The smallest example

```python
from embedfind import find_embedding, hosts, inner_codes

result = find_embedding(hosts.bb72(), inner_codes.steane())
print(result.status)
print(result.embedding)
```

```
found
Embedding(steane x 1 in bb72: code 7, |0> 31, |+> 32, Bell 1, GHZx 0, GHZz 0)
```

The Steane code sits on 7 of the 72 host qubits; 31 start in |0⟩, 32 in |+⟩, and the last 2 form a Bell pair.

Save it and draw it:

```python
result.embedding.save("steane_in_bb72.json", report=result.report)
result.embedding.plot().savefig("steane_in_bb72.png", dpi=200)
```

More examples: [examples/](examples/).

## What you get out

- `result.status`: `"found"` or `"not_found_within_budget"`.
- `result.embedding`: which host qubits hold the inner code, and the state of every other host qubit.
- `result.report`: the check: `ok`, the escape distance, and what happens to the host's other logical qubits.

How to use these: [docs/USING_RESULTS.md](docs/USING_RESULTS.md).

## Good to know

- **A search has a CPU budget** (default 600 s). `"not_found_within_budget"` does not mean that no embedding exists;
  try a larger budget or another seed.
- **The check is at code level**: errors happen once after the preparation, followed by one perfect round of checks.
  For gate and measurement errors, export a stim circuit
  ([docs/USING_RESULTS.md](docs/USING_RESULTS.md#7-a-stim-circuit-for-simulations)).
- **Escape distances are pairs (Z errors, X errors)**: the smallest weight of an undetected Z error, and of an
  undetected X error, that flips the target. (3, 2) means Z errors need 3 qubits, but an X error on 2 qubits can
  slip through.

## Documentation

| | |
|---|---|
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | a short tour: first search, reading the result, files, options, your own codes |
| [docs/GUI.md](docs/GUI.md) | the GUI in the browser (start it with `tools/run_gui.sh`, then open http://127.0.0.1:8501) |
| [docs/USING_RESULTS.md](docs/USING_RESULTS.md) | what to do with an embedding |
| [docs/CONCEPTS.md](docs/CONCEPTS.md) | what the words mean |
| [docs/FILE_FORMAT.md](docs/FILE_FORMAT.md) | the embedding file, field by field |
| [docs/FUNCTION_REFERENCE.md](docs/FUNCTION_REFERENCE.md) | every function and class, with all options |
| [examples/](examples/) | small scripts to run and copy from |

From the terminal:

    PYTHONPATH=src python3 -m embedfind verify steane_in_bb72.json
    PYTHONPATH=src python3 -m embedfind plot steane_in_bb72.json --out fig.pdf

## Tests

    PYTHONPATH=src python3 -m pytest                  # about 90 s
    PYTHONPATH=src python3 -m pytest -m slow          # about 6 min
    PYTHONPATH=src python3 tools/check_docs.py README.md    # runs a guide's code and compares the output

## How this package was made

embedfind was written with the help of Claude, an AI model by Anthropic, used through Claude Code. The authors set
the design and made all decisions. The code is checked by its test suite, and every embedding it returns is verified
exactly, independently of the search that found it.

## Licence

MIT, see [LICENSE](LICENSE).
