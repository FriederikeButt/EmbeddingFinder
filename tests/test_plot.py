import os

import pytest

from conftest import inventory
from embedfind import hosts

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

from embedfind.plot import host_layout, logicals_text, plot_embedding  # noqa: E402


@pytest.mark.parametrize("name", hosts.names() if hasattr(hosts, "names") else ["bb72"])
def test_layout_every_catalog_host(name):
    h = hosts.host(name)
    L = host_layout(h)
    assert len(L["qubits"]) == h.n and len(set(L["qubits"].values())) == h.n
    if L["kind"] == "bb_torus":                   # each X check next to 4 of its qubits is asserted inside
        assert len(L["xchecks"]) == len(L["zchecks"]) == h.n // 2


def test_sd48e_layout_grid():
    """sd48e: 12 x 8 grid with a shifted wrap"""
    L = host_layout(hosts.sd48("e"))
    assert L["size"] == (12, 8) and L["params"]["twist"] is not None


@pytest.mark.parametrize("key", ["B2", "F1", "B8"])
def test_plot_smoke(key, tmp_path):
    fig = plot_embedding(inventory(key), logicals=True)
    fig.savefig(os.path.join(tmp_path, "f.pdf"))
    fig.savefig(os.path.join(tmp_path, "f.svg"))



def test_plot_logicals_of_a_chosen_copy():
    """logicals_copy frames copy c's target logicals (here copy 2 of the 3-copy BB72 fixture B3)"""
    import matplotlib.pyplot as plt
    emb = inventory("B3")
    fig = plot_embedding(emb, logicals_copy=1)
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any("(copy 2)" in t for t in texts) and not any("(copy 1)" in t for t in texts if "target" in t)
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_embedding(emb, logicals_copy=3)


def test_plot_stabilizers():
    """chosen host checks appear in the legend with their names and weights; a missing row is an error"""
    import matplotlib.pyplot as plt
    emb = inventory("B3")
    fig = plot_embedding(emb, stabilizers_x=[0, 5], stabilizers_z=[7])
    texts = [t.get_text() for t in fig.axes[0].texts]
    h = emb.host
    for typ, r in (("X", 0), ("X", 5), ("Z", 7)):
        assert "%s check %s (weight 6)" % (typ, h.check_name(typ, r)) in texts
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_embedding(emb, stabilizers_z=[h.HZ.shape[0]])
