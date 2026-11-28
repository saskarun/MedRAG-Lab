"""Per-query KPIs: retrieval accuracy, multi-hop accuracy, faithfulness, latency (+ supporting metrics)."""
import re, logging
import numpy as np
from . import llm, config

log = logging.getLogger('kpis')
from .store import STORE, tok

CITE = re.compile(r"\[Source:\s*([^,\]]+),\s*([^\]]+)\]")


def _ctx_ids(st):
    return [STORE.chunks[i].section.split("#")[0] for i, _ in st.get("context", [])]


def _base_sec(s): return s.split("#")[0]


def retrieval_metrics(st, gold):
    """Rank-aware retrieval metrics against gold evidence sections (chunks of one section count as that section)."""
    ranked = _ctx_ids(st)
    empty = {"recall": None, "precision": None, "mrr": None, "ndcg": None, "hit_at_1": None, "hit_any": None, "complete": None}
    if not gold: return empty
    g, got = set(gold), set(ranked)
    uniq = list(dict.fromkeys(ranked))                    # first occurrence of each section, in rank order
    dcg = sum(1 / np.log2(r + 2) for r, x in enumerate(uniq) if x in g)
    idcg = sum(1 / np.log2(r + 2) for r in range(min(len(g), max(len(uniq), 1))))
    return {"recall": len(got & g) / len(g),
            "precision": len([x for x in ranked if x in g]) / max(len(ranked), 1),
            "mrr": next((1 / (r + 1) for r, x in enumerate(uniq) if x in g), 0.0),
            "ndcg": float(dcg / idcg) if idcg else 0.0,
            "hit_at_1": bool(uniq and uniq[0] in g), "hit_any": bool(got & g), "complete": g <= got}


def citation_coverage(ans):
    """Share of substantive answer lines (>=6 words, not headings/table rules) that carry a [Source: ...] citation."""
    lines = [l for l in ans.splitlines() if len(l.split()) >= 6 and not l.lstrip().startswith("#") and not re.fullmatch(r"[\s|:\-]+", l)]
    return (sum(1 for l in lines if CITE.search(l)) / len(lines)) if lines else None


def retrieval_agreement(st):
    """Hybrid only: Jaccard overlap of the BM25 and dense top-k sections. Low = the two retrievers disagree (fusion matters)."""
    b, d = st.get("bm25_hits"), st.get("dense_hits")
    if not b or not d: return None
    k = st["hyper"]["top_k"]
    sb = {STORE.chunks[i].section.split("#")[0] for i, _ in b[:k]}; sd = {STORE.chunks[i].section.split("#")[0] for i, _ in d[:k]}
    return len(sb & sd) / len(sb | sd) if sb | sd else None


def citation_validity(ans, st):
    removed = st.get("citations_removed", 0)           # citations stripped because they referenced nothing retrieved
    cites = CITE.findall(ans)
    if not cites: return 0.0, removed
    valid_secs = {(STORE.chunks[i].doc.lower(), STORE.chunks[i].section.lower()) for i, _ in st.get("context", [])}
    valid_sec_only = {s[1] for s in valid_secs}
    ok = sum(1 for d, s in cites if s.strip().lower() in valid_sec_only or (d.strip().lower(), s.strip().lower()) in valid_secs)
    return ok / (len(cites) + removed), len(cites) + removed


def lexical_faithfulness(ans, st):
    ctx = set(tok(" ".join(STORE.chunks[i].text for i, _ in st.get("context", []))))
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n", CITE.sub("", ans)) if len(tok(s)) >= 4]
    if not sents: return 0.0
    sup = [len(set(tok(s)) & ctx) / len(set(tok(s))) for s in sents]
    return float(np.mean([min(1.0, x / 0.7) for x in sup]))


def judge(question, answer, ctx_text, gold_answer):
    """LLM-as-judge. Returns dict or None."""
    if not llm.llm_available(): return None
    sys = ("You are a strict clinical-compliance evaluator. Return ONLY JSON: "
           '{"faithfulness":0-1 (fraction of answer claims supported by CONTEXT),"completeness":0-1 (coverage of REFERENCE answer facts),'
           '"correct":true|false}')
    user = f"QUESTION: {question}\nREFERENCE: {gold_answer or 'n/a'}\nCONTEXT:\n{ctx_text[:6000]}\nANSWER:\n{answer}"
    try:
        out, u = llm.call_llm(sys, user)
        j = llm.parse_json(out)
        if isinstance(j, dict): return {**j, "usage": u}
    except Exception as e:
        log.warning("LLM judge failed (%s); falling back to lexical scoring", e)
    return None


def token_recall(answer, gold):
    g = set(tok(gold)); a = set(tok(answer))
    return len(g & a) / len(g) if g else None


def compute_kpis(st, bench=None):
    ans = st.get("answer", "")
    gold = (bench or {}).get("gold_evidence")
    rm = retrieval_metrics(st, gold)
    cv, ncite = citation_validity(ans, st)
    ctx_text = "\n".join(STORE.chunks[i].text for i, _ in st.get("context", []))
    refused = bool(st.get("refusal"))
    jd = None if refused else judge(st["query"], ans, ctx_text, (bench or {}).get("gold_answer"))
    # Faithfulness = claim-level support (LLM judge, else lexical overlap). Blended with citation validity when the answer
    # cites sources; an uncited answer is NOT penalised here (citation_validity=0 is reported separately). A refusal makes
    # no factual claims, so faithfulness is undefined (None) and excluded from averages.
    faith = None if refused else (float(jd["faithfulness"]) if jd and "faithfulness" in jd else lexical_faithfulness(ans, st))
    if faith is not None and ncite:
        faith = 0.7 * faith + 0.3 * cv
    comp = float(jd["completeness"]) if jd and "completeness" in jd else (token_recall(ans, (bench or {}).get("gold_answer", "")))
    # multi-hop: fraction of required hops (gold evidence) present in context AND answer mentions the gold entities
    mh = None
    if bench:
        ents = bench.get("gold_entities", [])
        low = ans.lower()
        ent_cov = np.mean([(e.lower() in low) or all(w in low for w in e.lower().split()) for e in ents]) if ents else 1.0
        mh = float((rm["recall"] or 0) * 0.6 + ent_cov * 0.4)
    lat = st.get("total_ms", 0)
    usage = st.get("usage", {}) or {}
    usage_in = usage.get("input_tokens", 0) + (jd or {}).get("usage", {}).get("input_tokens", 0)
    usage_out = usage.get("output_tokens", 0) + (jd or {}).get("usage", {}).get("output_tokens", 0)
    stage = st.get("timings", {}) or {}
    tot = sum(stage.values()) or 1.0
    bottleneck = max(stage, key=stage.get) if stage else None
    ctx_idx = {i for i, _ in st.get("context", [])}
    g_hits = {i for i, _ in st.get("graph_hits", [])}
    answer_correct = None
    if not refused and bench:
        answer_correct = bool(jd["correct"]) if jd and isinstance(jd.get("correct"), bool) else ((comp or 0) >= 0.6)
    return {
        "ndcg": rm["ndcg"], "hit_at_1": rm["hit_at_1"], "hit_any": rm["hit_any"], "complete_evidence": rm["complete"],
        "answer_correct": answer_correct, "citation_coverage": None if refused else citation_coverage(ans),
        "invalid_citations": 0 if not ncite else round(ncite * (1 - cv)),
        "bottleneck_stage": bottleneck, "bottleneck_share": (stage[bottleneck] / tot) if bottleneck else None,
        "retrieval_agreement": retrieval_agreement(st) if st.get("mode") == "hybrid" else None,
        "seed_count": len(st.get("seeds", [])) if st.get("mode") == "graph" else None,
        "seed_hit": (len(st.get("seeds", [])) > 0) if st.get("mode") == "graph" else None,
        "subgraph_nodes": len(st.get("sub_nodes", {})) if st.get("mode") == "graph" else None,
        "subgraph_edges": len(st.get("sub_edges", [])) if st.get("mode") == "graph" else None,
        "graph_chunk_share": (len(ctx_idx & g_hits) / len(ctx_idx)) if st.get("mode") == "graph" and ctx_idx else None,
        "est_cost_usd": (usage_in * config.PRICE_IN_PER_M + usage_out * config.PRICE_OUT_PER_M) / 1e6 if (config.PRICE_IN_PER_M or config.PRICE_OUT_PER_M) else None,
        "ttft_ms": None,    # filled by the streaming endpoint (time to first token)
        "retrieval_accuracy": rm["recall"], "precision": rm["precision"], "mrr": rm["mrr"],
        "multi_hop_accuracy": mh, "faithfulness": faith, "latency_ms": lat,
        "completeness": comp, "citation_validity": cv, "citations": ncite,
        "context_chunks": len(st.get("context", [])), "context_tokens": len(ctx_text.split()),
        "refused": refused, "phi_redactions": st.get("phi_redactions", 0),
        "empty_retrieval": len(st.get("context", [])) == 0,
        "llm_calls": usage.get("calls", 0) + (jd or {}).get("usage", {}).get("calls", 0),
        "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0),
        "judge": "llm" if jd else "lexical", "judge_fallback": bool(llm.llm_available() and not refused and not jd),
        "stage_ms": st.get("timings", {}),
    }


def percentiles(xs):
    if not xs: return {}
    a = np.array(xs)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()), "max": float(a.max()),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}
