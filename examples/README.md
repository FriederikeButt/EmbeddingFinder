# Examples

Small scripts to run and to copy from. Run them from the `embedfind` folder, for example

    python3 examples/01_minimal.py

They find embedfind by themselves (each script adds `../src` to the Python path), so no setup is needed beyond
`numpy` and `python-sat`. Scripts that write files take an output folder as an optional argument (default: the
current folder). Each script starts with a comment that says what it does and what it prints.

Start here, in this order:

| script | what it shows |
|---|---|
| [01_minimal.py](01_minimal.py) | the smallest search: Steane code in BB72 |
| [02_read_the_result.py](02_read_the_result.py) | which host qubit does what; is the embedding good; the moved logical qubit |
| [03_save_and_load.py](03_save_and_load.py) | save to a JSON file, load, re-check; read the file without embedfind |
| [04_make_figure.py](04_make_figure.py) | draw the embedding (needs matplotlib) |
| [05_options.py](05_options.py) | allowed states, all spectators in \|+⟩, what "not found" looks like |
| [06_own_inner_code.py](06_own_inner_code.py) | your own inner code (the Shor code) |
| [07_stim_circuit.py](07_stim_circuit.py) | a stim circuit for simulations (needs stim) |

More:

| script | what it does |
|---|---|
| [verify_file.py](verify_file.py) | check a saved embedding file: `python3 examples/verify_file.py FILE.json [--stim]` |
| [bb72_figure.py](bb72_figure.py) | Steane in BB72 with a PDF and a 600-dpi PNG figure, and the logicals as text |
| [quadcycle_figure.py](quadcycle_figure.py) | Steane in the quadcycle code q72 [[72,6,8]], drawn as six sectors |

What to do with the results: [docs/USING_RESULTS.md](../docs/USING_RESULTS.md).
