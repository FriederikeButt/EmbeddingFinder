#!/bin/bash
# Optional GUI for embedfind (the Python API is the main interface).  Local only: http://127.0.0.1:8501 on this
# computer, no usage statistics, no Deploy button, no file watcher (see .streamlit/config.toml; the same settings are
# passed here so they hold even if the config file is missing).  Open the address in a browser; Ctrl-C stops it.
# Jobs go to $EMBEDFIND_JOBS (default ~/.embedfind/jobs).
cd "$(dirname "$0")/.."
# Python: $PY if set, else the python.org Python 3.9 on macOS if present, else python3 (it needs streamlit).
MAC_PY=/Library/Frameworks/Python.framework/Versions/3.9/bin/python3
if [ -z "$PY" ]; then if [ -x "$MAC_PY" ]; then PY=$MAC_PY; else PY=python3; fi; fi
PYTHONPATH=src exec "$PY" -m streamlit run src/embedfind/gui/app.py --server.address 127.0.0.1 \
    --browser.gatherUsageStats false --client.toolbarMode minimal --server.fileWatcherType none "$@"
