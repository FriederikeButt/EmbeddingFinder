# Using the GUI

A page in your browser to set up a search by clicking, watch it run, and look at the result. It does the same as the
Python functions and saves everything to files. It runs only on your own computer and sends nothing anywhere.

## Start and stop

From the `embedfind` folder:

    tools/run_gui.sh

then open **http://127.0.0.1:8501**. Stop it with **Ctrl-C** in the terminal; restart it after changing the code.
It needs `streamlit`; to use a specific Python: `PY=/path/to/python3 tools/run_gui.sh`.

## First search

1. Keep the sidebar defaults: host **bb72**, inner code **steane**, 1 copy, escape distance 3.
2. In the **Run** tab, press **Run**. After a few seconds it says *Finished: found*.
3. The **Result** tab shows the figure, the tables and download buttons.

## The sidebar: your question

| section | setting | meaning |
|---|---|---|
| 1. Codes | Host code | pick one, or upload your own H_X, H_Z (.npz or .json) |
| | Inner code | pick one, or type checks, one per line: `X 0 2 4 6`, `Z 1 2 5 6` (qubits from 0) |
| | Copies | how many copies of the inner code |
| 2. Goal | Escape distance d_t | every undetected error that flips the target must act on at least d_t qubits (usually 3) |
| | What counts as detected | *host checks + spectator logicals* (default) or *host checks only* |
| 3. Other host qubits | \|0⟩, \|+⟩, Bell, GHZ | which states the other host qubits may have |
| | Bell pairs may join | any two qubits, or only qubits sharing a host check |
| | Spectator logicals | any mix, all \|+̄⟩, or at most K in \|0̄⟩ |
| 4. Search | CPU budget, Seed | time limit; random start (try another if nothing is found) |
| | Advanced | search method and symmetries; defaults are fine |

Every setting has a **?** with a one-line explanation.

## The tabs

- **Run**: start or stop a search; shows CPU time, the attempts and the log. You can close the browser; the search
  continues and is saved.
- **Result**: the figure (with options to draw the target logicals, host checks and detectors), the host definition,
  tables (escape distance per detector model, spectators, qubit roles, harmful errors by weight), the logicals as
  text and download buttons.
- **Verify embedding**: upload an `embedding.json` and press **Verify**; everything is recomputed.
- **Jobs**: earlier searches, newest first; **Open** shows one again.

## Where the files are

Each search is saved in `~/.embedfind/jobs/<date>-<time>-search/`. The folder is hidden in Finder: press
**Cmd-Shift-G** and type `~/.embedfind/jobs`, or run `open ~/.embedfind/jobs`. For a visible folder, start with
`EMBEDFIND_JOBS=~/Documents/embedfind_jobs tools/run_gui.sh`.

The files: [USING_RESULTS.md, section 9](USING_RESULTS.md#9-results-from-the-gui). Load `embedding.json` in Python with
`Embedding.load("embedding.json")`.

## If something looks wrong

| what you see | what to do |
|---|---|
| Run says *Finished*, Result says *No result yet* | wait a few seconds |
| *not_found_within_budget* | raise the budget, try another seed, or allow more states |
| a code change has no effect | restart the GUI |
| the page does not load | check that `tools/run_gui.sh` is running; use http://127.0.0.1:8501 |
