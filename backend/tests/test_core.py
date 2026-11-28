import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
from app import store, prompts
from app.config import Hyper
from app.workflows.pipelines import run_pipeline
from app.graph import kg


@pytest.fixture(scope="module", autouse=True)
def corpus():
    store.load_sample()


def secs(st): return {store.STORE.chunks[i].section for i, _ in st["context"]}


def test_chunking_sections():
    cs = store.chunk_doc("x.txt", "T\nSection A-1.1 Foo\nhello world\nSection A-1.2 Bar\nbye", 50)
    assert [c.section for c in cs] == ["intro", "A-1.1", "A-1.2"]


def test_hybrid_exact_lookup():
    st = run_pipeline("hybrid", "Does CPT 85610 require pre-authorization?", "claims", Hyper())
    assert "CLM-ADJ-2.1" in secs(st)


def test_graph_multihop_reaches_three_docs():
    st = run_pipeline("graph", "A patient on warfarin is prescribed fluconazole and needs extra INR tests. Are these covered under which CPT code?", "claims", Hyper(hop_depth=3, top_k=6))
    assert {"FORM-INF-2.1", "SOP-ANT-4.3", "CLM-ADJ-2.1"} <= secs(st)


def test_hop_depth_changes_subgraph():
    a = run_pipeline("graph", "fluconazole warfarin", "clinical", Hyper(hop_depth=1))
    b = run_pipeline("graph", "fluconazole warfarin", "clinical", Hyper(hop_depth=3))
    assert len(b["sub_nodes"]) >= len(a["sub_nodes"])


def test_node_filter_and_bypass():
    full = run_pipeline("graph", "fluconazole warfarin", "clinical", Hyper())
    nodes = [n for n in full["sub_nodes"] if n != "warfarin"]
    f = run_pipeline("graph", "fluconazole warfarin", "clinical", Hyper(), active_nodes=nodes)
    assert "warfarin" not in f["sub_nodes"]
    b = run_pipeline("hybrid", "warfarin", "clinical", Hyper(), disabled=["rerank", "bm25"])
    assert any(t["node"] == "bm25" and t["status"] == "bypassed" for t in b["trace"])


def test_refusal_and_phi():
    assert prompts.check_refusal("clinical", "What dose should I take of warfarin?")
    assert not prompts.check_refusal("clinical", "What is the target INR range?")
    t, n = prompts.redact_phi("SSN 123-45-6789 mail a@b.com MRN: 1234567")
    assert n == 3 and "123-45" not in t
