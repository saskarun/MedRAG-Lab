"""Retrieval-only diagnostics (no answer synthesis, no judge). Read-only: builds an in-process index, writes nothing.

Usage:  .venv/bin/python backend/tools/retrieval_diag.py [--offline] [--hop 2] [--topk 5] [--chunk 500]
  --offline  ignore OPENROUTER_API_KEY (rule-based graph extraction; free and fast, but graph quality differs)
Prints, per benchmark question and per pipeline stage, which gold evidence sections were found, plus aggregate recall.
"""
import argparse, json, os, sys, pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--offline", action="store_true"); ap.add_argument("--hop", type=int, default=2)
ap.add_argument("--topk", type=int, default=5); ap.add_argument("--chunk", type=int, default=500)
a = ap.parse_args()
if a.offline:
    os.environ["OPENROUTER_API_KEY"] = ""
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app import store, config                                    # noqa: E402
from app.config import Hyper                                     # noqa: E402
from app.workflows.pipelines import run_pipeline                 # noqa: E402
from app.eval import load_bench                                  # noqa: E402

H = Hyper(top_k=a.topk, hop_depth=a.hop, chunk_size=a.chunk)
store.add_documents({p.name: p.read_text() for p in sorted(config.SAMPLE_DIR.glob("*.txt"))}, H)
S = store.STORE
base = lambda i: S.chunks[i].section.split("#")[0]
found = lambda hits: {base(i) for i, _ in hits}


def run(mode, q, **kw):
    return run_pipeline(mode, q["question"], q.get("practice_area", "clinical"), H, disabled=["synthesize"], **kw)


rows, agg = [], {"bm25": [], "dense": [], "rrf": [], "hybrid": [], "graph_hits": [], "vector": [], "graph": []}
for q in load_bench():
    gold = set(q["gold_evidence"]); rec = lambda s: len(gold & s) / len(gold)
    h, g = run("hybrid", q), run("graph", q)
    stage = {"bm25": found(h.get("bm25_hits", [])[:a.topk]), "dense": found(h.get("dense_hits", [])[:a.topk]),
             "rrf": found(h.get("fused", [])[:a.topk]), "hybrid": found(h["context"]),
             "graph_hits": found(g.get("graph_hits", [])), "vector": found(g.get("vec_hits", [])), "graph": found(g["context"])}
    for k, v in stage.items(): agg[k].append(rec(v))
    seeds = g.get("seeds", [])
    rows.append({"id": q["id"], "cat": q["category"], "gold": sorted(gold), "missed_hybrid": sorted(gold - stage["hybrid"]),
                 "missed_graph": sorted(gold - stage["graph"]), "seeds": seeds, "n_subgraph_nodes": len(g.get("sub_nodes", {})),
                 "recall": {k: round(rec(v), 2) for k, v in stage.items()}})
print(json.dumps({"params": H.model_dump(), "graph": {"nodes": S.graph.number_of_nodes(), "edges": S.graph.number_of_edges(), **{k: v for k, v in S.stats.items() if "extract" in k or "fallback" in k}},
                  "mean_recall_by_stage": {k: round(sum(v) / len(v), 3) for k, v in agg.items()}, "questions": rows}, indent=1))
