"""Benchmark runner: repeats each benchmark question N times for latency percentiles and aggregates accuracy."""
import json, time
import numpy as np
from . import config
from .config import Hyper
from .workflows.pipelines import run_pipeline
from .kpis import compute_kpis, percentiles

WEIGHTS = (0.3, 0.3, 0.4)


def bootstrap_ci(xs, n=2000, seed=0):
    """95% bootstrap CI of the mean. Returns (lo, hi) or None when there are fewer than 2 samples."""
    if len(xs) < 2: return None
    rng = np.random.default_rng(seed)
    a = np.array(xs, dtype=float)
    m = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare_modes(out):
    """Paired per-question comparison (graph - hybrid) on overall accuracy, with a bootstrap CI on the mean difference."""
    h = {r["id"]: r for r in out["hybrid"]["rows"]}; g = {r["id"]: r for r in out["graph"]["rows"]}
    diffs, cats, wins = [], {}, {"graph": 0, "hybrid": 0, "tie": 0}
    for qid in h:
        a, b = h[qid]["kpis"].get("overall"), g[qid]["kpis"].get("overall")
        if a is None or b is None: continue
        d = b - a
        diffs.append(d); cats.setdefault(h[qid]["category"].split("_")[0] + "_hop" if h[qid]["category"] != "single_hop" else "single_hop", []).append(d)
        wins["tie" if abs(d) < 0.01 else "graph" if d > 0 else "hybrid"] += 1
    ci = bootstrap_ci(diffs)
    return {"n": len(diffs), "mean_diff_overall": float(np.mean(diffs)) if diffs else None, "ci95": ci,
            "significant": bool(ci and (ci[0] > 0 or ci[1] < 0)), "wins": wins,
            "by_category": {c: {"n": len(v), "mean_diff": float(np.mean(v))} for c, v in cats.items()},
            "note": "Positive = Graph RAG better. 'significant' means the 95% CI of the mean paired difference excludes 0."}


def load_bench():
    return json.loads(config.BENCHMARK_PATH.read_text())


def overall(k):
    r = k.get("retrieval_accuracy"); m = k.get("multi_hop_accuracy"); f = k.get("faithfulness")
    vals = [(v, w) for v, w in zip((r, m, f), WEIGHTS) if v is not None]
    return sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None


def run_one(mode, q, hyper, repeats=1, **kw):
    lats, stage, last, kp = [], {}, None, None
    for _ in range(repeats):
        st = run_pipeline(mode, q["question"], q.get("practice_area", "clinical"), hyper, **kw)
        kp = compute_kpis(st, q)
        lats.append(kp["latency_ms"])
        for s, v in kp["stage_ms"].items(): stage.setdefault(s, []).append(v)
        last = st
    kp["overall"] = overall(kp)
    return kp, last, lats, stage


def run_benchmark(hyper: Hyper, repeats: int = 3, modes=("hybrid", "graph")):
    bench = load_bench()
    out = {}
    for mode in modes:
        rows, all_lat, stages = [], [], {}
        t0 = time.perf_counter()
        for q in bench:
            kp, st, lats, sg = run_one(mode, q, hyper, repeats)
            all_lat += lats
            for s, v in sg.items(): stages.setdefault(s, []).extend(v)
            rows.append({"id": q["id"], "category": q["category"], "question": q["question"], "kpis": {k: v for k, v in kp.items() if k != "stage_ms"},
                         "latency": percentiles(lats), "answer": st.get("answer", "")})
        wall = time.perf_counter() - t0
        def avg(key, cat=None):
            xs = [r["kpis"][key] for r in rows if r["kpis"].get(key) is not None and (cat is None or r["category"].startswith(cat))]
            return float(np.mean(xs)) if xs else None
        rate = lambda key: (lambda xs: float(np.mean(xs)) if xs else None)([float(r["kpis"][key]) for r in rows if r["kpis"].get(key) is not None])
        out[mode] = {
            "rows": rows,
            "ndcg": avg("ndcg"), "mrr": avg("mrr"), "precision": avg("precision"),
            "hit_at_1": rate("hit_at_1"), "complete_evidence_rate": rate("complete_evidence"),
            "answer_correct_rate": rate("answer_correct"), "citation_coverage": avg("citation_coverage"),
            "citation_validity": avg("citation_validity"),
            "slo": {f"within_{t // 1000}s": float(np.mean([x <= t for x in all_lat])) for t in config.SLO_MS},
            "overall_accuracy_ci95": bootstrap_ci([r["kpis"]["overall"] for r in rows if r["kpis"].get("overall") is not None]),
            "graph_diagnostics": ({"seed_hit_rate": rate("seed_hit"), "mean_subgraph_nodes": avg("subgraph_nodes"),
                                   "graph_chunk_share": avg("graph_chunk_share")} if mode == "graph" else
                                  {"bm25_dense_agreement": avg("retrieval_agreement")}),
            "overall_accuracy": avg("overall"),
            "retrieval_accuracy": avg("retrieval_accuracy"), "multi_hop_accuracy": avg("multi_hop_accuracy"),
            "faithfulness": avg("faithfulness"), "completeness": avg("completeness"),
            "per_category": {c: {"overall": avg("overall", c), "retrieval": avg("retrieval_accuracy", c), "faithfulness": avg("faithfulness", c)}
                             for c in ("single_hop", "multi_hop")},
            "latency": percentiles(all_lat), "latency_samples": all_lat,
            "stage_latency": {s: percentiles(v) for s, v in stages.items()},
            "throughput_qpm": len(all_lat) / wall * 60,
            "cost": {"llm_calls": float(np.mean([r["kpis"]["llm_calls"] for r in rows])),
                     "tokens_in": float(np.mean([r["kpis"]["tokens_in"] for r in rows])),
                     "tokens_out": float(np.mean([r["kpis"]["tokens_out"] for r in rows]))},
            "reliability": {"refusal_rate": float(np.mean([r["kpis"]["refused"] for r in rows])),
                            "empty_retrieval_rate": float(np.mean([r["kpis"]["empty_retrieval"] for r in rows])),
                            "hallucination_rate": (1 - avg("faithfulness")) if avg("faithfulness") is not None else None},
        }
    if len(out) == 2: out["comparison"] = compare_modes(out)
    return out
