"""embedfind GUI.  Launch:  tools/run_gui.sh   (local only, 127.0.0.1, usage statistics off)

The app never calls find_embedding itself: Run writes a job folder and starts ``python -m embedfind run-job DIR``
(embedfind.jobs); the Run tab polls the folder every 2 s.  Results come only from the job's result.json.
"""
import json
import os
import sys

if __package__ in (None, ""):                       # streamlit runs this file as a script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st  # noqa: E402

from embedfind import jobs  # noqa: E402
from embedfind.gui import forms  # noqa: E402

st.set_page_config(page_title="embedfind", layout="wide")
st.title("embedfind")
st.caption("Find a way to move a small code (the inner code) into a large code block (the host), and check it "
           "exactly. **How:** set your question in the sidebar on the left, press **Run** in the Run tab, then open "
           "the Result tab. You get which host qubits hold the inner code, the starting state of every other host "
           "qubit, a figure, the escape distance and files to download. 'Not found within budget' only means that "
           "the search ran out of time. Jobs are saved in %s. Help: docs/GUI.md in the embedfind folder."
           % jobs.jobs_root())

ss = st.session_state
ss.setdefault("job", None)

# ------------------------------------------------------------------------------------------------ sidebar: question
SRC = {"catalog": "built-in list", "custom": "type my own"}
HSRC = {"catalog": "built-in list", "upload HX/HZ": "upload my own (H_X, H_Z)"}
with st.sidebar:
    # 1. codes ----------------------------------------------------------------------------------------------------
    st.header("1. Codes")
    st.caption("The **host** is the large code block; the **inner code** is the small code whose qubits are placed "
               "on some of the host's qubits.")
    hsrc = st.radio("Host code from", list(HSRC), format_func=HSRC.get, horizontal=True, key="hsrc",
                    help="Built-in list: host codes shipped with embedfind (definitions and sources in "
                         "embedfind/codes/catalog.py). Upload: any CSS code as .npz or .json with 0/1 matrices HX, HZ.")
    host_choice, host_err = None, None
    if hsrc == "catalog":
        names = forms.host_names()
        host_choice = st.selectbox("Host code", names, index=names.index("bb72"), key="host")
        st.caption(forms.host_info(host_choice))
    else:
        up = st.file_uploader("HX, HZ (.npz or .json)", type=["npz", "json"], key="hup")
        if up is not None:
            try:
                host_choice = forms.host_from_upload(up.name, up.getvalue())
                st.caption("n = %d, k = %d" % (host_choice.n, host_choice.k))
            except Exception as e:  # noqa: BLE001
                host_err = str(e)
                st.error(host_err)
    isrc = st.radio("Inner code from", list(SRC), format_func=SRC.get, horizontal=True, key="isrc",
                    help="Built-in list: inner codes shipped with embedfind (embedfind/codes/inner.py). Type my own: "
                         "any CSS code with one logical qubit, given by its check supports; distances, logicals, a "
                         "fault-tolerant check and the automorphisms are derived exactly.")
    inner_choice, inner_obj = None, None
    if isrc == "catalog":
        inner_choice = st.selectbox("Inner code", forms.inner_names(), key="inner")
        from embedfind.inner_codes import by_name
        inner_obj = by_name(inner_choice)
        st.caption(forms.INNER_INFO.get(inner_choice, ""))
    else:
        txt = st.text_area("Check supports, qubits numbered from 0: one line per check, 'X 0 2 4 6' or 'Z ...'; "
                           "optional 'LX ...', 'LZ ...' for the logicals",
                           "X 0 2 4 6\nX 1 2 5 6\nX 3 4 5 6\nZ 0 2 4 6\nZ 1 2 5 6\nZ 3 4 5 6", key="supports")
        cname = st.text_input("Name (optional)", "", key="cname")
        try:
            inner_obj = forms.custom_inner(txt, cname)
            inner_choice = inner_obj
            st.caption("%s: [[%d,1,%d]], fault-tolerant check: %s, %d automorphisms%s" % (
                inner_obj.name, inner_obj.n, inner_obj.d, inner_obj.check.kind, len(inner_obj.automorphisms),
                "" if inner_obj.automorphisms_complete else " (a subgroup)"))
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    nmax = max(1, (host_choice.n if host_choice is not None and not isinstance(host_choice, str) else
                   __import__("embedfind").hosts.host(host_choice).n if isinstance(host_choice, str) else 7)
               // (inner_obj.n if inner_obj is not None else 7))
    copies = st.number_input("Copies of the inner code", 1, nmax, 1, key="copies",
                             help="How many disjoint copies of the inner code to place in one host block.")

    # 2. goal -----------------------------------------------------------------------------------------------------
    st.header("2. Goal")
    dmax = min(inner_obj.d if inner_obj is not None else 3, 5)
    distance = st.number_input("Escape distance d_t", 2, max(2, dmax), min(3, max(2, dmax)), key="distance",
                               help="The smallest error that flips the inner logical without being detected must "
                                    "have weight at least d_t (counted separately for Z errors and X errors). "
                                    "At most the inner code distance, and at most 5.")
    detectors = st.selectbox("What counts as detected", list(forms.DETECTORS), format_func=forms.DETECTORS.get,
                             key="det",
                             help="Host checks + spectator logicals (default): an error is detected if it flips a "
                                  "host check or a host logical whose value the preparation fixes (a spectator). "
                                  "Host checks only: spectators are not used.")

    # 3. outside qubits -------------------------------------------------------------------------------------------
    st.header("3. Other host qubits")
    st.caption("The search chooses a state for every host qubit not used by the inner code. All states below are "
               "allowed by default; untick one to forbid it (for example no GHZ triples, to save CNOTs).")
    roles = [r for r, lab in forms.ROLE_LABELS.items()
             if st.checkbox(lab, value=True, key="role_" + r, help=forms.ROLE_HELP[r])]
    BC = {"any": "any two host qubits", "local": "only qubits that share a host check"}
    bell_c = st.radio("Bell pairs may join", list(BC), format_func=BC.get, key="bellc",
                      help="Any: the two qubits of a Bell pair can be anywhere in the host. Only qubits that share "
                           "a host check: neighbours in the host's check graph (easier with local connectivity).")
    ZM = {"any": "any mix", "0 (all |+̄⟩)": "all |+̄⟩", "≤ K": "at most K in |0̄⟩"}
    zmode = st.radio("Spectator logicals", list(ZM), format_func=ZM.get, key="zmode",
                     help="The host's other logical qubits (spectators) end up in a fixed logical state, |0̄⟩ or "
                          "|+̄⟩, set by the preparation. 'All |+̄⟩' asks for none in |0̄⟩ (needed when consuming "
                          "the state must not measure data logicals); it makes the search harder.")
    mzf = None if zmode == "any" else (0 if zmode.startswith("0") else st.number_input("K", 0, 50, 1, key="K"))

    # 4. search settings ------------------------------------------------------------------------------------------
    st.header("4. Search")
    budget = st.slider("CPU budget (s)", 10, 3600, 120, key="budget",
                       help="The search stops after this much CPU time and reports 'not found within budget' "
                            "(never a proof that no embedding exists).")
    seed = st.number_input("Seed", 0, 10 ** 6, 0, key="seed",
                           help="Random seed. If a search is not found, another seed often helps.")
    with st.expander("Advanced"):
        method = st.selectbox("Method", ["auto", "anneal", "sat", "sat-sym"], key="method",
                              help="auto: SAT first for small hosts (n ≤ 50), annealing first for larger ones. "
                                   "anneal: simulated annealing. sat: exact SAT model. sat-sym: SAT restricted to "
                                   "embeddings symmetric under a host automorphism.")
        symmetry = st.selectbox("Host symmetries", ["auto", "none", "nauty"], key="sym",
                                help="Automorphisms of the host used to reduce the search. auto: built-in groups, "
                                     "else nauty. nauty: always compute them with nauty. none: do not use them.")
        pen = st.number_input("|0̄⟩ penalty (annealing)", 0.0, 100.0, 10.0, key="pen",
                              help="How strongly annealing prefers |+̄⟩ over |0̄⟩ spectators.")

tab_run, tab_res, tab_ver, tab_jobs = st.tabs(["Run", "Result", "Verify embedding", "Jobs"])


@st.cache_resource(show_spinner=False, max_entries=8)
def _load_embedding(path, mtime):
    from embedfind import Embedding
    return Embedding.load(path)


def _embedding(job_dir):
    path = os.path.join(job_dir, "embedding.json")
    try:
        return _load_embedding(path, os.path.getmtime(path))
    except Exception:                             # noqa: BLE001
        return None


def _table(rows):
    """a table without row numbers (st.table always shows the index): Markdown, '|' escaped"""
    if not rows:
        return
    cols = list(rows[0])
    cell = lambda v: "" if v is None else str(v).replace("|", "\\|").replace("\n", " ")
    st.markdown("\n".join(["| " + " | ".join(cell(c) for c in cols) + " |", "|" + "---|" * len(cols)]
                          + ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows]))


def _default_check(host, H, qubits):
    """the check with the most qubits on the given copy (first such row)"""
    import numpy as np
    sub = H[:, sorted(int(q) for q in qubits)]
    return int(np.argmax(sub.sum(axis=1)))


@st.cache_resource(show_spinner=False, max_entries=32)
def _detectors(path, mtime, side, model):
    from embedfind.detectors import detectors
    return detectors(_load_embedding(path, mtime), side, model)


def _job_detectors(job_dir, side, model):
    path = os.path.join(job_dir, "embedding.json")
    return _detectors(path, os.path.getmtime(path), side, model)


def _plot_code_mtime():
    """last change of the figure code: figures drawn before it are redrawn (new style)"""
    from embedfind.plot import figure, style
    return max(os.path.getmtime(figure.__file__), os.path.getmtime(style.__file__))


def _view_figure(job_dir, c, sx, sz, dx=(), dz=()):
    """figure with the target logicals of copy c (0-based; None = no logicals) filled, the chosen host checks and
    detectors marked; drawn once, then kept in the job folder (figure.svg for copy 1 alone, figure_copy<c>.svg,
    views/<hash>.svg for other choices); redrawn when it is older than the figure code (figure.svg also rewrites
    figure.png and figure.pdf)"""
    if c is not None and not (sx or sz or dx or dz):
        out = os.path.join(job_dir, "figure.svg" if c == 0 else "figure_copy%d.svg" % (c + 1))
    else:
        import hashlib
        os.makedirs(os.path.join(job_dir, "views"), exist_ok=True)
        key = json.dumps([c, list(sx), list(sz), [(d.label, d.qubits) for d in dx], [(d.label, d.qubits) for d in dz]])
        out = os.path.join(job_dir, "views", "%s_%s.svg" % ("nologicals" if c is None else "copy%d" % (c + 1),
                                                           hashlib.sha1(key.encode()).hexdigest()[:12]))
    if not os.path.exists(out) or os.path.getmtime(out) < _plot_code_mtime():
        try:
            with st.spinner("Drawing the figure (about a second the first time) ..."):
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig = _embedding(job_dir).plot(logicals=c is not None, logicals_copy=c or 0,
                                               stabilizers_x=list(sx), stabilizers_z=list(sz),
                                               detectors_x=list(dx), detectors_z=list(dz))
                fig.savefig(out + ".tmp", format="svg")
                if os.path.basename(out) == "figure.svg":
                    fig.savefig(os.path.join(job_dir, "figure.png"), dpi=200)
                    fig.savefig(os.path.join(job_dir, "figure.pdf"))
                plt.close(fig)
                os.replace(out + ".tmp", out)
        except Exception as e:                    # noqa: BLE001
            st.warning("Could not draw the figure: %r" % (e,))
            return None
    return out


DET_HELP = ("A detector is an operator whose measured value is fixed by the preparation, so a flipped value reveals "
            "an error. 'D' detectors are products of host checks (stabilizers) with a deterministic outcome; 'S' "
            "detectors are host logicals fixed by the preparation (spectators), which count as detectors only in the "
            "model 'checks+spectators'. X-type detectors catch Z errors; Z-type detectors catch X errors. The list is "
            "one basis of the detector group (not unique): the one with the lowest total weight.")


def show_figure(job_dir):
    """the figure with the copy, host-check and detector choices, their supports and the host definition"""
    svg, png = os.path.join(job_dir, "figure.svg"), os.path.join(job_dir, "figure.png")
    emb = _embedding(job_dir) if os.path.exists(svg) else None
    if emb is None:                               # no embedding (not found) or no vector figure: show what exists
        if os.path.exists(png):
            st.image(png)
        return
    host = emb.host
    c1, c2, c3 = st.columns(3)
    sel = c1.selectbox("Target logicals", list(range(emb.m)) + [-1],     # -1: none (None means "no selection")
                       format_func=lambda c: "none" if c < 0 else ("copy %d" % (c + 1) if emb.m > 1 else "show"),
                       key="lcopy_%s" % job_dir,
                       help="The figure fills the qubits of the target X̄ (red) and Z̄ (green) of the chosen copy, on the host "
                            "lattice and in that copy's diagram. 'none': no logical operators.")
    sel = None if sel < 0 else sel
    show = c2.checkbox("Show host stabilizers", key="stab_%s" % job_dir,
                       help="Mark chosen host checks (stabilizer generators) in the figure: the j-th chosen X check "
                            "is a red dot \"j\" on every qubit it acts on, Z checks are blue. On BB hosts the dot also "
                            "marks the check's own position.")
    showd = c3.checkbox("Show detectors", key="det_%s" % job_dir, help=DET_HELP)
    sx, sz, dx, dz = [], [], [], []
    if show:
        cq = emb.copies[sel or 0]
        a, b = st.columns(2)
        sx = a.multiselect("X checks (up to 4)", list(range(host.HX.shape[0])),
                           default=[_default_check(host, host.HX, cq)], max_selections=4,
                           format_func=lambda r: host.check_name("X", r), key="sx_%s_%s" % (job_dir, sel),
                           help="Default: the X check with the most qubits on the selected copy.")
        sz = b.multiselect("Z checks (up to 4)", list(range(host.HZ.shape[0])),
                           default=[_default_check(host, host.HZ, cq)], max_selections=4,
                           format_func=lambda r: host.check_name("Z", r), key="sz_%s_%s" % (job_dir, sel),
                           help="Default: the Z check with the most qubits on the selected copy.")
    if showd:
        own = getattr(emb, "detectors", None) or "checks+spectators"
        models = ["checks+spectators", "checks"] + (["checks+readouts"] if own == "checks+readouts" else [])
        model = st.radio("Detector model", models, index=models.index(own) if own in models else 0, horizontal=True,
                         key="dmodel_%s" % job_dir,
                         format_func=lambda m_: {"checks+spectators": "host checks + spectators",
                                                 "checks": "host checks only",
                                                 "checks+readouts": "host checks + readouts"}[m_]
                         + (" (this search)" if m_ == own else ""),
                         help="Which measured operators count as detectors; the escape distance of this model is "
                              "in the table below.")
        DX, DZ = _job_detectors(job_dir, "X", model), _job_detectors(job_dir, "Z", model)

        def opt(d):
            if d.kind == "checks":
                nm = d.check_names[0] if len(d.checks) == 1 else "%d checks" % len(d.checks)
                return "%s · weight %d · %s" % (d.label, d.weight, nm)
            return "%s · weight %d · %s" % (d.label, d.weight, d.kind)
        a, b = st.columns(2)
        dx_l = a.multiselect("X-type detectors, catch Z errors (%d; up to 4)" % len(DX), list(range(len(DX))),
                             default=[0] if DX else [], max_selections=4, format_func=lambda i: opt(DX[i]),
                             key="dx_%s_%s" % (job_dir, model), help=DET_HELP)
        dz_l = b.multiselect("Z-type detectors, catch X errors (%d; up to 4)" % len(DZ), list(range(len(DZ))),
                             default=[0] if DZ else [], max_selections=4, format_func=lambda i: opt(DZ[i]),
                             key="dz_%s_%s" % (job_dir, model), help=DET_HELP)
        dx, dz = [DX[i] for i in dx_l], [DZ[i] for i in dz_l]
    fig = _view_figure(job_dir, sel, sx, sz, dx, dz)
    if fig:
        st.image(fig, width=900)              # vector figure: sharp at any screen size
    if sx or sz:
        from embedfind.gui.hostdef import check_support_text
        st.markdown("\n".join("- %s **%s%d** = %s" % ("🔴" if t == "X" else "🔵", t, k + 1,
                                                       check_support_text(host, t, r))
                               for t, rs in (("X", sx), ("Z", sz)) for k, r in enumerate(rs)))
    if showd:
        st.markdown("\n".join("- %s **%s-type %s**" % ("🟧" if d.side == "X" else "🟩", d.side, d.describe(host))
                               for d in dx + dz))
        with st.expander("All detectors of this model (%d X-type, %d Z-type)" % (len(DX), len(DZ))):
            st.caption(DET_HELP)
            st.markdown("\n".join("- **%s-type %s**" % (d.side, d.describe(host)) for d in DX + DZ) or "none")
    with st.expander("Host code: %s (definition)" % (host.name or "custom"), expanded=True):
        st.markdown(forms.host_definition(host))


def show_result(job_dir):
    p = jobs.poll(job_dir)
    res = p["result"]
    if not res:
        st.info("No result yet (state: %s). The result and figure appear here by themselves a few seconds after "
                "the job finishes; the page checks every 2 s." % p["state"])
        return
    st.subheader("Status: %s" % res.get("status"))
    if res.get("scope"):
        st.caption(res["scope"])
    if res.get("error"):
        st.code(res["error"])
    rep = res.get("report")
    files = res.get("files") or {}
    show_figure(job_dir)
    if rep:
        emb = _embedding(job_dir)
        for title, caption, rows in forms.report_tables(rep, res.get("counts"),
                                                        getattr(emb, "detectors", None) if emb else None):
            st.markdown("**%s**" % title)
            st.caption(caption)
            _table(rows)
        with st.expander("How are these numbers computed (no circuits)?"):
            st.markdown(forms.HOW_COMPUTED)
    lt = os.path.join(job_dir, "logicals.txt")
    if os.path.exists(lt):
        st.text(open(lt).read())
    cols = st.columns(4)
    names = ["embedding.json", "figure.pdf", "figure.png", "figure.svg", "logicals.txt", "result.json",
             "escape_X.stim", "escape_Z.stim", "best_state.json"]
    k = 0
    for fn in names:
        path = os.path.join(job_dir, fn)
        if os.path.exists(path):
            with open(path, "rb") as f:
                cols[k % 4].download_button(fn, f.read(), file_name=fn, key="dl_%s_%s" % (job_dir, fn))
            k += 1
    del files


with tab_run:
    c1, c2 = st.columns(2)
    can_run = host_choice is not None and inner_choice is not None
    if c1.button("Run", disabled=not can_run, type="primary"):
        spec = forms.search_spec(host_choice, inner_choice, copies, distance, detectors, roles, bell_c, None, None,
                                 mzf, pen, method, symmetry, budget, seed)
        d = jobs.new_job(spec)
        jobs.launch(d)
        ss.job = d
    if c2.button("Stop", disabled=ss.job is None):
        r = jobs.stop(ss.job)
        st.warning("Stopped in %.2f s" % r["seconds"])

    @st.fragment(run_every="2s")
    def live():
        if ss.job is None:
            st.info("Set the question in the sidebar and press Run.")
            return
        p = jobs.poll(ss.job)
        st.write("**Job** %s — state **%s** — CPU %.1f s of %s s" % (
            os.path.basename(ss.job), p["state"], p["cpu"], json.load(open(os.path.join(ss.job, "job.json"))).get(
                "budget", "")))
        att = [x["attempt"] for x in p["progress"] if x.get("event") == "attempt"]
        if att:
            _table([dict(method=a["method"], outcome=a["outcome"], cpu=a["cpu_seconds"],
                           restrictions="; ".join(a["restrictions"])) for a in att])
        if p["result"]:
            st.success("Finished: %s (see the Result tab)" % p["result"].get("status"))
        else:
            st.caption("When the job finishes, the result and figure take a few seconds to load in the Result tab "
                       "(the page checks every 2 s).")
            if ss.get("shown") != ss.job:        # this fragment refreshes only the Run tab: redraw the whole page
                ss.shown = ss.job                # once so that the Result tab shows the finished job
                st.rerun(scope="app")
        if p["log_tail"]:
            st.code("\n".join(p["log_tail"][-10:]))
    live()

with tab_res:
    if ss.job:
        show_result(ss.job)
    else:
        st.info("No job selected.")

with tab_ver:
    st.markdown(
        "Check an **existing embedding** from scratch: no search is run and no number stored in the file is "
        "trusted. Use it for an embedding from an earlier run, from someone else, or edited by hand.\n\n"
        "**What is checked (exactly):**\n"
        "1. The host and inner code are rebuilt from the file and must match the stored fingerprint.\n"
        "2. Every host qubit has exactly one role: code qubit, |0⟩, |+⟩, Bell pair or GHZ triple.\n"
        "3. The inner logicals X̄, Z̄ extend to host logicals that act trivially on the prepared qubits "
        "and pair correctly.\n"
        "4. The escape distance (Z errors, X errors) in each detector model: the smallest undetected error "
        "that flips the inner logical, for one ideal round of host checks (code level, no circuit).\n"
        "5. The spectators: how many host logicals end fixed in |+̄⟩ and in |0̄⟩.\n\n"
        "**Input:** an `embedding.json` written by embedfind (a search job, `Embedding.save` or the Python "
        "API). **Output:** the report and figure, shown in the Run and Result tabs.")
    upv = st.file_uploader("Embedding file (embedding.json)", type=["json"], key="vup")
    dv = st.number_input("Required escape distance d_t (0 = the distance the file claims)", 0, 5, 0, key="vdist",
                         help="The embedding passes only if its escape distance is at least d_t.")
    if upv is not None and st.button("Verify"):
        spec = dict(kind="verify", embedding=json.loads(upv.getvalue().decode()), distance=(dv or None), plot=True)
        d = jobs.new_job(spec)
        jobs.launch(d)
        ss.job = d
        st.info("Verification job started: %s (60 s limit); results in the Run / Result tabs." % os.path.basename(d))

with tab_jobs:
    lst = jobs.list_jobs()
    if lst:
        _table([{k: v for k, v in j.items() if k != "dir"} for j in lst[:50]])
        pick = st.selectbox("Open job", [j["name"] for j in lst], key="pick")
        if st.button("Open"):
            ss.job = [j["dir"] for j in lst if j["name"] == pick][0]
            st.rerun()
    else:
        st.info("No jobs yet.")
