"""Child process of :func:`embedfind.isolate.run_isolated`: ``python -u -m embedfind._isolate_child JOB.pkl RESULT.pkl``.

Runs under the RLIMIT_CPU set by the parent before exec.  Progress lines go to stdout with the prefix
``@@EFP `` (one JSON object per line, flushed); the result is pickled as ("ok", value) or ("error", traceback text).
"""
import importlib
import json
import pickle
import sys
import traceback


def _progress_line(d):
    sys.stdout.write("@@EFP " + json.dumps(d, default=str) + "\n")
    sys.stdout.flush()


def main() -> int:
    job_path, res_path = sys.argv[1], sys.argv[2]
    with open(job_path, "rb") as f:
        job = pickle.load(f)
    try:
        obj = importlib.import_module(job["module"])
        for part in job["qualname"].split("."):
            obj = getattr(obj, part)
        kw = dict(job["kwargs"])
        if job.get("progress_kw"):
            kw[job["progress_kw"]] = _progress_line
        value = obj(*job["args"], **kw)
        out = ("ok", value)
    except Exception:
        out = ("error", traceback.format_exc())
    with open(res_path, "wb") as f:
        pickle.dump(out, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
