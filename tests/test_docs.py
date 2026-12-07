"""Documentation: every public object has a docstring; links in the docs resolve; the guide's examples print what the
guide shows (slow; kissat only: the guide's numbers are from kissat, pysat can return another valid embedding)."""
import importlib
import inspect
import os
import re
import subprocess
import sys

import pytest

import embedfind as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = ["README.md", "docs/GETTING_STARTED.md", "docs/CONCEPTS.md", "docs/FUNCTION_REFERENCE.md", "docs/GUI.md",
        "docs/USING_RESULTS.md", "docs/FILE_FORMAT.md", "examples/README.md"]
RUNNABLE = ["README.md", "docs/GETTING_STARTED.md", "docs/USING_RESULTS.md"]     # code blocks with checked output
TOP = ["find_embedding", "verify", "Embedding", "InnerCode", "Code", "BBCode", "TricycleCode", "QuadcycleCode",
       "CheckSpec", "Automorphism", "Budget", "Resources", "SpectatorRule", "SearchResult"]


def _public_members(cls):
    for n, o in vars(cls).items():
        if n.startswith("_"):
            continue
        f = o.fget if isinstance(o, property) else getattr(o, "__func__", o)
        if callable(f):
            yield n, f


def test_top_level_docstrings():
    missing = [n for n in TOP if not inspect.getdoc(getattr(E, n))]
    assert not missing
    assert E.__doc__ and "find_embedding" in E.__doc__


def test_class_member_docstrings():
    V = importlib.import_module("embedfind.verify")
    O = importlib.import_module("embedfind.options")
    missing = []
    for cls in (E.Embedding, E.InnerCode, E.Code, E.BBCode, E.TricycleCode, E.QuadcycleCode, E.Automorphism,
                V.VerificationReport, O.SearchResult, O.Attempt, O.Resources):
        missing += ["%s.%s" % (cls.__name__, n) for n, f in _public_members(cls) if not inspect.getdoc(f)]
    assert not missing, missing


def test_catalogue_function_docstrings():
    from embedfind import hosts, inner_codes
    from embedfind.circuits import export_stim
    from embedfind.plot import host_layout, logicals_text, plot_embedding
    fs = [getattr(hosts, n) for n in dir(hosts) if not n.startswith("_") and inspect.isfunction(getattr(hosts, n))]
    fs += [getattr(inner_codes, n) for n in ("steane", "usc13", "usc", "rsc9", "rsc", "qrm15", "cc19", "by_name",
                                             "inner_isomorphism")]
    fs += [export_stim, plot_embedding, logicals_text, host_layout]
    assert not [f.__name__ for f in fs if not inspect.getdoc(f)]


def test_version_matches_pyproject():
    txt = open(os.path.join(ROOT, "pyproject.toml")).read()
    assert re.search(r'^version = "([^"]+)"', txt, re.M).group(1) == E.__version__


def _slug(heading):
    """GitHub's anchor of a Markdown heading"""
    h = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return h.replace(" ", "-")


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_resolve(doc):
    """every relative link points to an existing file, and every #anchor to a heading of that file"""
    text = open(os.path.join(ROOT, doc)).read()
    base = os.path.dirname(os.path.join(ROOT, doc))
    bad = []
    for target, anchor in re.findall(r"\]\(([^)#\s]*)(?:#([^)]*))?\)", text):
        if "://" in target:
            continue
        path = os.path.join(base, target) if target else os.path.join(ROOT, doc)
        if not os.path.exists(path):
            bad.append(target)
        elif anchor and path.endswith(".md"):
            heads = {_slug(h) for h in re.findall(r"^#+ (.+)$", open(path).read(), re.M)}
            if anchor not in heads:
                bad.append(target + "#" + anchor)
    assert not bad, bad


@pytest.mark.slow
@pytest.mark.parametrize("doc", RUNNABLE)
def test_guide_examples(doc):
    """tools/check_docs.py on a guide: every code block prints what the guide shows (GETTING_STARTED about 30 CPU s,
    the others about 5 CPU s; kissat)"""
    from embedfind.sat.backends import kissat_path
    if not kissat_path():
        pytest.skip("kissat absent: the guides' numbers are from kissat")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "tools", "check_docs.py"), os.path.join(ROOT, doc)],
                       capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
