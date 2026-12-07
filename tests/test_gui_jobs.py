"""Jobs (launch / poll / stop, CPU limit), CLI, export_stim, GUI forms, Streamlit AppTest, GUI config."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from conftest import INV, inventory

from embedfind import jobs
from embedfind.circuits import export_stim
from embedfind.gui import forms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def _wait(d, timeout=60):
    t = time.time()
    while jobs.poll(d)["state"] == "running" and time.time() - t < timeout:
        time.sleep(0.2)
    return jobs.poll(d)


def test_job_tri27_steane_end_to_end(tmp_path):
    spec = forms.search_spec("tri27", "steane", roles=["zero", "plus", "bell"], budget=20)
    d = jobs.new_job(spec, root=str(tmp_path))
    jobs.launch(d)
    p = _wait(d)
    assert p["state"] == "done" and p["result"]["status"] == "found"
    for fn in ("embedding.json", "figure.png", "figure.pdf", "figure.svg", "logicals.txt", "escape_X.stim",
               "escape_Z.stim"):
        assert os.path.exists(os.path.join(d, fn)), fn
    assert p["result"]["report"]["ok"] and [x["name"] for x in jobs.list_jobs(str(tmp_path))] == [os.path.basename(d)]


def test_job_stop_kills_group_within_3s(tmp_path):
    spec = forms.search_spec("bb72", "steane", max_zero_fixed=0, budget=60, seed=1)
    d = jobs.new_job(spec, root=str(tmp_path))
    jobs.launch(d)
    time.sleep(2.5)
    pids = jobs._pids(d)
    assert len(pids) >= 2                                       # job process + isolated search child
    r = jobs.stop(d)
    assert r["seconds"] <= 3.0 and r["alive"] == []
    time.sleep(0.2)
    assert all(subprocess.run(["ps", "-p", str(p)], capture_output=True).returncode != 0 for p in pids)
    assert jobs.poll(d)["state"] == "stopped"


def test_job_cpu_limit_kills_busy_job(tmp_path):
    d = jobs.new_job(dict(kind="selftest_busy", cpu_limit=1), root=str(tmp_path))
    jobs.launch(d)
    p = _wait(d, 30)
    assert p["state"] == "failed" and p.get("returncode") in (-24, -9)


def test_verify_job(tmp_path):
    emb = json.load(open(os.path.join(INV, "B1.json")))
    d = jobs.new_job(dict(kind="verify", embedding=emb, plot=False), root=str(tmp_path))
    jobs.launch(d)
    p = _wait(d)
    assert p["result"]["status"] == "verified" and p["result"]["report"]["spectators"]["f_X"] == 11


def test_cli_verify_and_plot(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), MPLBACKEND="Agg")
    r = subprocess.run([PY, "-m", "embedfind", "verify", os.path.join(INV, "B1.json")], capture_output=True, text=True,
                       env=env, timeout=120)
    assert r.returncode == 0 and json.loads(r.stdout)["escape"]["checks+spectators"] == [3, 3]
    out = str(tmp_path / "f.pdf")
    r = subprocess.run([PY, "-m", "embedfind", "plot", os.path.join(INV, "B1.json"), "--out", out],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and os.path.getsize(out) > 1000


def test_export_stim_shape():
    """B1 (Steane in BB72): 72 qubits, one observable, deterministic without noise; W adds the fixed spectators"""
    e = inventory("B1")
    for b in ("X", "Z"):
        c = export_stim(e, basis=b)
        assert c.num_qubits == 72 and c.num_observables == 1
        assert not c.without_noise().compile_detector_sampler().sample(4, append_observables=True).any()
        assert c.num_detectors > export_stim(e, basis=b, detectors="checks").num_detectors or b == "Z"
    with pytest.raises(ValueError):
        export_stim(e, basis="Y")


def test_forms(tmp_path):
    n, X, Z, LX, LZ = forms.parse_supports("n 7\nX 0 2 4 6\nX 1,2,5,6\nX 3 4 5 6\nZ 0 2 4 6\nZ 1 2 5 6\nZ 3 4 5 6 # c")
    assert n == 7 and len(X) == 3 and X[1] == [1, 2, 5, 6] and LX is None
    q = forms.custom_inner("X 0 2 4 6\nX 1 2 5 6\nX 3 4 5 6\nZ 0 2 4 6\nZ 1 2 5 6\nZ 3 4 5 6")
    assert q.name == "steane" and q.d == 3
    with pytest.raises(ValueError):
        forms.parse_supports("Y 1 2")
    from embedfind import hosts
    h = hosts.bb72()
    buf = tmp_path / "h.npz"
    np.savez(buf, HX=h.HX, HZ=h.HZ)
    hu = forms.host_from_upload("h.npz", buf.read_bytes())
    assert hu.n == 72 and hu.k == 12
    hj = forms.host_from_upload("h.json", json.dumps(dict(HX=h.HX.tolist(), HZ=h.HZ.tolist())).encode())
    assert np.array_equal(hj.HX, h.HX)
    from embedfind.cli import build_question
    spec = json.loads(json.dumps(forms.search_spec(hu, q, 1, 3, max_zero_fixed=0, budget=30)))
    host, inner, m, kw = build_question(spec)
    assert host.n == 72 and inner.n == 7 and kw["spectators"].max_zero_fixed == 0 and kw["budget"].cpu_seconds == 30


def test_gui_config_local_only():
    txt = open(os.path.join(ROOT, ".streamlit", "config.toml")).read()
    assert 'address = "127.0.0.1"' in txt and "gatherUsageStats = false" in txt
    assert 'toolbarMode = "minimal"' in txt and 'fileWatcherType = "none"' in txt
    sh = open(os.path.join(ROOT, "tools", "run_gui.sh")).read()
    assert "--server.address 127.0.0.1" in sh and "--browser.gatherUsageStats false" in sh
    assert "--client.toolbarMode minimal" in sh and "--server.fileWatcherType none" in sh


def test_streamlit_apptest_smoke(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    monkeypatch.setenv("EMBEDFIND_JOBS", str(tmp_path))
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "src", "embedfind", "gui", "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "embedfind" and [b.label for b in at.button][:2] == ["Run", "Stop"]
    at.radio(key="isrc").set_value("custom").run()
    assert not at.exception


def test_code_descriptions():
    """every built-in host and inner code shown in the GUI has a description with its parameters"""
    from embedfind import hosts, inner_codes
    for n in forms.host_names():
        info = forms.host_info(n)
        h = hosts.PUBLISHED[n]
        assert info.startswith("[[%d,%d" % h[:2]) and "," in info, n
    for q in ("steane", "usc13", "rsc9"):                       # small ones built here (the large ones are slow)
        c = inner_codes.by_name(q)
        assert forms.INNER_INFO[q].startswith("[[%d,1,%d]]" % (c.n, c.d)), q
    assert set(forms.INNER_INFO) == set(forms.inner_names())
    assert set(forms.ROLE_HELP) == set(forms.ROLE_LABELS) and "checks+readouts" not in forms.DETECTORS


def test_host_definitions_match_matrices():
    """the check supports stated in the GUI's host definitions are exactly the rows of H_X / H_Z (every catalogue
    host, every check), and check names are unique"""
    from embedfind import hosts
    from embedfind.gui import hostdef
    for n in hosts.names():
        h = hosts.host(n)
        for typ, H in (("X", h.HX), ("Z", h.HZ)):
            for r in range(H.shape[0]):
                assert hostdef.predicted_support(h, typ, r) == set(int(q) for q in np.flatnonzero(H[r])), (n, typ, r)
            assert len({h.check_name(typ, r) for r in range(H.shape[0])}) == H.shape[0], (n, typ)
        text = forms.host_definition(h)
        assert text.startswith("**%s**" % n) and "[[%d,%d" % (h.n, h.k) in text, n
    from embedfind import Code
    custom = Code(hosts.bb72().HX, hosts.bb72().HZ, name="mine")
    assert "q0 … q71" in forms.host_definition(custom) and "distance not computed" in forms.host_definition(custom)


def test_result_tab_copy_and_stabilizers(tmp_path, monkeypatch):
    """Result tab of a 3-copy job: copy selector, 'Show host stabilizers' with default checks on the chosen copy,
    figure files drawn on demand, host definition shown"""
    pytest.importorskip("streamlit")
    monkeypatch.setenv("EMBEDFIND_JOBS", str(tmp_path))
    from streamlit.testing.v1 import AppTest
    emb = json.load(open(os.path.join(INV, "B3.json")))
    d = jobs.new_job(dict(kind="verify", embedding=emb, plot=True), root=str(tmp_path))
    jobs.launch(d)
    assert _wait(d)["result"]["status"] == "verified"
    at = AppTest.from_file(os.path.join(ROOT, "src", "embedfind", "gui", "app.py"), default_timeout=90)
    at.session_state["job"] = d
    at.session_state["shown"] = d
    at.run()
    assert not at.exception
    assert any(e.label == "Host code: bb72 (definition)" for e in at.expander)
    [c for c in at.checkbox if c.label == "Show host stabilizers"][0].check().run()
    sel = {m.label: m.value for m in at.multiselect}
    host = inventory("B3").host
    cq = set(int(q) for q in emb["copies"][0])
    for typ, H in (("X", host.HX), ("Z", host.HZ)):
        r = sel["%s checks (up to 4)" % typ][0]
        assert len(cq & set(np.flatnonzero(H[r]))) == max(len(cq & set(np.flatnonzero(row))) for row in H)
    sel = [s for s in at.selectbox if s.label == "Target logicals"][0]
    assert sel.options == ["copy 1", "copy 2", "copy 3", "none"]
    sel.set_value(1).run()
    assert not at.exception and not at.warning
    [s for s in at.selectbox if s.label == "Target logicals"][0].set_value(-1).run()
    assert not at.exception and not at.warning
    views = sorted(os.listdir(os.path.join(d, "views")))
    assert len(views) == 3 and views[1].startswith("copy2_") and views[2].startswith("nologicals_")
    with open(os.path.join(d, "views", views[2])) as f:
        assert "target" not in f.read()                         # no logical operators in the legend


def test_report_tables_and_detectors_in_gui(tmp_path, monkeypatch):
    """Result tab: readable tables (no raw JSON), 'Show detectors' draws and lists detectors"""
    pytest.importorskip("streamlit")
    monkeypatch.setenv("EMBEDFIND_JOBS", str(tmp_path))
    from streamlit.testing.v1 import AppTest
    emb = json.load(open(os.path.join(INV, "B3.json")))
    d = jobs.new_job(dict(kind="verify", embedding=emb, plot=True), root=str(tmp_path))
    jobs.launch(d)
    res = _wait(d)["result"]
    titles = [t for t, _, _ in forms.report_tables(res["report"], res["counts"], "checks+spectators")]
    assert titles == ["Escape distance", "Escape distance per copy", "Spectators", "Host qubit roles",
                      "Harmful errors by weight"]
    roles = forms.report_tables(res["report"], res["counts"])[3][2]
    assert roles[0]["role"] == "code qubits" and roles[-1]["number"] == 72
    at = AppTest.from_file(os.path.join(ROOT, "src", "embedfind", "gui", "app.py"), default_timeout=90)
    at.session_state["job"] = d
    at.session_state["shown"] = d
    at.run()
    assert not at.exception and not at.json
    [c for c in at.checkbox if c.label == "Show detectors"][0].check().run()
    assert not at.exception and not at.warning
    sel = {m.label.split(" (")[0]: m.value for m in at.multiselect}
    assert sel["X-type detectors, catch Z errors"] == [0] and sel["Z-type detectors, catch X errors"] == [0]
    assert any("X-type D1" in m.value for m in at.markdown)
    at.radio(key="dmodel_%s" % d).set_value("checks").run()
    assert not at.exception


def test_embedding_file_is_self_explaining(tmp_path):
    """saved files start with _readme, carry names, are compact, and load unchanged"""
    from embedfind import Embedding, verify
    emb = inventory("B3")
    p = str(tmp_path / "e.json")
    emb.save(p, report=verify(emb))
    text = open(p).read()
    d = json.loads(text)
    assert list(d)[0] == "_readme" and "docs/FILE_FORMAT.md" in d["_readme"][0]
    assert d["names"]["copies"][0] == emb.qubit_names(emb.copies[0])
    assert text.count("\n") < json.dumps(d, indent=1).count("\n") / 3   # not one number per line
    assert Embedding.load(p).same_roles(emb)
