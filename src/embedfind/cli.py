"""Command line:

    python -m embedfind run-job DIR                       # the job process (used by jobs.launch and the GUI)
    python -m embedfind search --config job.json --out DIR  # run a search job in the foreground
    python -m embedfind verify FILE [--distance d] [--detectors W] [--stim]
    python -m embedfind plot FILE --out fig.pdf
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time

__all__ = ["main", "run_job", "build_question"]


def _host(d):
    from . import hosts
    from .io import host_from_spec
    return hosts.host(d["name"]) if "name" in d else host_from_spec(d["spec"])


def _inner(d):
    from .codes.custom import from_spec
    from .inner_codes import by_name
    return by_name(d["name"]) if "name" in d else from_spec(d["spec"])


def build_question(spec: dict):
    """(host, inner, kwargs for find_embedding) from a job spec"""
    from .options import Budget, Resources, SpectatorRule
    host, inner = _host(spec["host"]), _inner(spec["inner"])
    r = spec.get("resources") or {}
    roles = frozenset(r.get("roles") or ("zero", "plus", "bell", "ghz_x", "ghz_z"))
    res = Resources(roles=roles, bell_candidates=r.get("bell_candidates", "any"), max_bell=r.get("max_bell"),
                    max_ghz=r.get("max_ghz"))
    sp = spec.get("spectators") or {}
    rule = SpectatorRule(max_zero_fixed=sp.get("max_zero_fixed"), prefer_plus=float(sp.get("prefer_plus", 10.0)))
    kw = dict(distance=int(spec.get("distance", 3)), method=spec.get("method", "auto"), resources=res,
              detectors=spec.get("detectors", "checks+spectators"), spectators=rule,
              symmetry=spec.get("symmetry", "auto"),
              budget=Budget(cpu_seconds=float(spec.get("budget", 120)),
                            per_instance_seconds=float(spec.get("per_instance", 300))),
              seed=int(spec.get("seed", 0)))
    return host, inner, int(spec.get("copies", 1)), kw


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def _report_dict(rep) -> dict:
    from .io import _jsonable
    return _jsonable(dict(ok=rep.ok, distance=rep.distance, inner_distance=rep.inner_distance, escape=rep.escape,
                          escape_per_target=rep.escape_per_target, spectators=rep.spectators,
                          harm_counts=getattr(rep, "harm_counts", None), c1=rep.c1, c2=rep.c2))


def _outputs(job_dir, emb, rep, plot=True):
    """embedding.json, logicals.txt, escape_{X,Z}.stim, figure.png/pdf (best effort for the figure / stim)"""
    out = {}
    emb.save(os.path.join(job_dir, "embedding.json"), report=rep)
    out["embedding"] = "embedding.json"
    try:
        from .plot import logicals_text
        with open(os.path.join(job_dir, "logicals.txt"), "w") as f:
            f.write(logicals_text(emb))
        out["logicals"] = "logicals.txt"
    except Exception as e:                                  # noqa: BLE001  (text is optional)
        out["logicals_error"] = repr(e)
    try:
        from .circuits import export_stim
        for b in ("X", "Z"):
            with open(os.path.join(job_dir, "escape_%s.stim" % b), "w") as f:
                f.write(str(export_stim(emb, basis=b)))
        out["stim"] = ["escape_X.stim", "escape_Z.stim"]
    except Exception as e:                                  # noqa: BLE001
        out["stim_error"] = repr(e)
    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from .plot import plot_embedding
            fig = plot_embedding(emb)
            fig.savefig(os.path.join(job_dir, "figure.png"), dpi=200)
            fig.savefig(os.path.join(job_dir, "figure.pdf"))
            fig.savefig(os.path.join(job_dir, "figure.svg"))
            plt.close(fig)
            out["figure"] = ["figure.png", "figure.pdf", "figure.svg"]
        except Exception as e:                              # noqa: BLE001
            out["figure_error"] = repr(e)
    return out


def run_job(job_dir: str) -> int:
    spec = json.load(open(os.path.join(job_dir, "job.json")))
    prog_path = os.path.join(job_dir, "progress.jsonl")
    lock = threading.Lock()

    def emit(d):
        with lock:
            with open(prog_path, "a") as f:
                f.write(json.dumps(d, default=str) + "\n")
    t0 = time.time()
    stop_hb = threading.Event()
    from .isolate import group_cpu          # imported here: an import inside the thread races the main thread
    from . import search as _search         # noqa: F401  (same reason)

    def heartbeat():
        while not stop_hb.wait(2.0):
            pids = [os.getpgrp()]
            cp = os.path.join(job_dir, "child_pids")
            if os.path.exists(cp):
                pids += [int(x) for x in open(cp).read().split() if x.strip()]
            cpu = sum((group_cpu(p) or 0.0) for p in set(pids))
            emit(dict(event="heartbeat", cpu=round(cpu, 1), wall=round(time.time() - t0, 1)))
    threading.Thread(target=heartbeat, daemon=True).start()
    kind = spec.get("kind", "search")
    emit(dict(event="start", kind=kind))
    try:
        if kind == "selftest_busy":
            x = 0
            while True:
                x += 1
        if kind == "verify":
            from .io import embedding_from_dict
            from .verify import verify
            emb = embedding_from_dict(spec["embedding"])
            rep = verify(emb, distance=spec.get("distance"), detectors=spec.get("detectors"))
            res = dict(status="verified" if rep.ok else "verify_failed", report=_report_dict(rep),
                       counts=emb.counts(), wall_s=round(time.time() - t0, 1))
            res["files"] = _outputs(job_dir, emb, rep, plot=spec.get("plot", True))
        else:
            from .search import find_embedding
            host, inner, m, kw = build_question(spec)
            r = find_embedding(host, inner, m, progress=lambda d: emit(dict(event="attempt", **d)), **kw)
            res = dict(status=r.status, scope=r.scope, cpu_seconds=r.cpu_seconds, best_cost=r.best_cost,
                       attempts=[a.to_dict() for a in r.attempts], wall_s=round(time.time() - t0, 1))
            if r.status == "found":
                res["report"] = _report_dict(r.report)
                res["counts"] = r.embedding.counts()
                res["files"] = _outputs(job_dir, r.embedding, r.report, plot=spec.get("plot", True))
            elif r.best_state is not None:
                r.best_state.save(os.path.join(job_dir, "best_state.json"))
                res["best_state"] = "best_state.json (NOT verified; use as init=)"
        _write(os.path.join(job_dir, "result.json"), res)
        emit(dict(event="done", status=res["status"]))
        return 0
    except Exception:
        import traceback
        tb = traceback.format_exc()
        _write(os.path.join(job_dir, "result.json"), dict(status="error", error=tb))
        emit(dict(event="error"))
        print(tb, file=sys.stderr)
        return 1
    finally:
        stop_hb.set()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m embedfind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run-job")
    a.add_argument("dir")
    a = sub.add_parser("search")
    a.add_argument("--config", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("verify")
    a.add_argument("file")
    a.add_argument("--distance", type=int, default=None)
    a.add_argument("--detectors", default=None)
    a.add_argument("--stim", action="store_true")
    a = sub.add_parser("plot")
    a.add_argument("file")
    a.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    if A.cmd == "run-job":
        return run_job(A.dir)
    if A.cmd == "search":
        os.makedirs(A.out, exist_ok=True)
        shutil.copy(A.config, os.path.join(A.out, "job.json"))
        rc = run_job(A.out)
        res = json.load(open(os.path.join(A.out, "result.json")))
        print(json.dumps({k: res.get(k) for k in ("status", "scope", "cpu_seconds", "best_cost")}, default=str))
        return rc
    if A.cmd == "verify":
        from .embedding import Embedding
        from .verify import verify
        emb = Embedding.load(A.file)
        rep = verify(emb, distance=A.distance, detectors=A.detectors, stim_check=A.stim)
        print(json.dumps(_report_dict(rep), indent=1, default=str))
        return 0 if rep.ok else 2
    if A.cmd == "plot":
        import matplotlib
        matplotlib.use("Agg")
        from .embedding import Embedding
        from .plot import plot_embedding
        fig = plot_embedding(Embedding.load(A.file))
        fig.savefig(A.out, dpi=200)
        print(A.out)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
