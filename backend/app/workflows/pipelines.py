"""LangGraph state machines for Hybrid RAG and Graph RAG with per-node timing and live bypass toggles."""
import re, time, logging
from typing import TypedDict, Annotated, Optional
import numpy as np
from langgraph.graph import StateGraph, START, END
from .. import llm, prompts, config
from ..config import Hyper
from ..embeddings import embed_texts, rerank_scores
from ..graph import kg
from ..store import STORE, tok

log = logging.getLogger('pipelines')
RERANK_ALPHA = 0.6   # weight of the cross-encoder score in the rerank blend (rest = RRF score)
LOCKED_STAGES = {'guardrail'}   # safety stages the public API may not bypass (unless ALLOW_GUARDRAIL_BYPASS=1)
HYBRID_NODES = ["route", "bm25", "dense", "rrf", "rerank", "guardrail", "synthesize"]
GRAPH_NODES = ["route", "extract_entities", "traverse", "vector", "merge", "guardrail", "synthesize"]


def _merge(a, b): return {**(a or {}), **(b or {})}
def _add(a, b): return (a or 0) + (b or 0)


def effective_disabled(disabled):
    """Strips safety-critical stages from a client-supplied bypass list. Returns (allowed, ignored)."""
    d = [x for x in dict.fromkeys(disabled or [])]
    if config.ALLOW_GUARDRAIL_BYPASS:
        return d, []
    return [x for x in d if x not in LOCKED_STAGES], [x for x in d if x in LOCKED_STAGES]


class S(TypedDict, total=False):
    query: str; area: str; mode: str; hyper: dict
    disabled: list; active_nodes: Optional[list]; active_edges: Optional[list]
    bm25_hits: list; dense_hits: list; fused: list; context: list    # lists of (chunk_idx, score)
    seeds: list; sub_nodes: dict; sub_edges: list; graph_hits: list; vec_hits: list
    refusal: Optional[str]; answer: str; citations_removed: int; defer_synth: bool; synth_prompt: tuple; phi_redactions: int
    warnings: Annotated[list, lambda a, b: (a or []) + (b or [])]; timings: Annotated[dict, _merge]; usage: Annotated[dict, _merge]; trace: Annotated[list, lambda a, b: (a or []) + (b or [])]


def timed(name):
    def deco(fn):
        def wrapper(state: S):
            off = name in (state.get("disabled") or [])
            t = time.perf_counter()
            out = {} if off else (fn(state) or {})
            ms = (time.perf_counter() - t) * 1000
            out["timings"] = {name: 0.0 if off else ms}
            out["trace"] = [{"node": name, "status": "bypassed" if off else "ran", "ms": round(ms, 2)}]
            return out
        return wrapper
    return deco


def citation_ids(state) -> set:
    """Section / node ids a citation may legitimately reference for this answer (retrieved context + visited subgraph)."""
    ids = set()
    for i, _ in state.get("context", []):
        s = STORE.chunks[i].section.lower()
        ids |= {s, s.split("#")[0]}
    g = STORE.graph
    for n in state.get("sub_nodes", {}):
        ids.add(n)
        if g is not None and n in g: ids.add(g.nodes[n]["label"].lower())
    return ids


def H(state) -> Hyper: return Hyper(**state["hyper"])


# ---------- shared nodes ----------
@timed("route")
def n_route(state: S):
    return {}


@timed("guardrail")
def n_guardrail(state: S):
    ref = prompts.check_refusal(state["area"], state["query"])
    return {"refusal": ref}


def _context_text(state: S):
    parts, total = [], 0
    for idx, _ in state.get("context", []):
        c = STORE.chunks[idx]
        text, n = prompts.redact_phi(c.text)
        total += n
        parts.append(f'<document source="{c.doc}" section="{c.section}">\n{text}\n</document>')
    return "\n\n".join(parts), total


def _graph_text(state: S):
    g = STORE.graph
    lines = []
    for u, v, k in state.get("sub_edges", [])[:40]:
        d = g.edges[u, v, k]
        lines.append(f"({g.nodes[u]['label']}) -[{d['relation']}]-> ({g.nodes[v]['label']})  [Node: {', '.join(d['chunks'][:2])}]")
    return "<graph>\n" + "\n".join(lines) + "\n</graph>" if lines else ""


def _lexical_answer(state: S):
    """Offline extractive fallback when the LLM is unavailable."""
    q = set(tok(state["query"]))
    out = []
    for idx, _ in state.get("context", [])[:3]:
        c = STORE.chunks[idx]
        sents = re.split(r"(?<=[.])\s+", c.text)
        best = sorted(sents, key=lambda s: -len(q & set(tok(s))))[:2]
        out.append(" ".join(best) + f" [Source: {c.doc}, {c.section}]")
    return "\n".join(f"- {o}" for o in out) or "No supporting context was retrieved; the answer cannot be verified from the corpus."


@timed("synthesize")
def n_synth(state: S):
    guard_on = "guardrail" not in (state.get("disabled") or [])
    if state.get("refusal") and guard_on:
        return {"answer": state["refusal"], "usage": {"refused": 1}}
    ctx, ctx_phi = _context_text(state)
    gtxt = _graph_text(state) if state["mode"] == "graph" else ""
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    if state.get("defer_synth") and ctx and llm.llm_available():
        # streaming path: the API layer streams the LLM call itself
        user = f"Question: {state['query']}\n\n# Retrieved context\n{ctx}\n" + (f"\n# Knowledge graph relations\n{gtxt}\n" if gtxt else "")
        return {"answer": "", "synth_prompt": (prompts.build_system_prompt(state["area"], state["mode"]), user), "phi_redactions": ctx_phi}
    if not ctx:
        ans = "No relevant context was retrieved. This cannot be verified from the indexed documents."
    elif llm.llm_available():
        user = f"Question: {state['query']}\n\n# Retrieved context\n{ctx}\n" + (f"\n# Knowledge graph relations\n{gtxt}\n" if gtxt else "")
        try:
            ans, usage = llm.call_llm(prompts.build_system_prompt(state["area"], state["mode"]), user)
        except Exception as e:
            log.warning("synthesis LLM failed: %s", e)
            ans = _lexical_answer(state) + f"\n\n(LLM unavailable: {type(e).__name__}; extractive fallback used.)"
            return {"answer": prompts.redact_phi(ans)[0], "usage": usage, "phi_redactions": ctx_phi,
                    "warnings": [f"Answer synthesis LLM failed ({type(e).__name__}); extractive fallback used."]}
    else:
        ans = _lexical_answer(state) + "\n\n(Extractive fallback: OPENROUTER_API_KEY not set.)"
    n = 0
    if guard_on:                       # PHI redaction applies in every practice area
        ans, n = prompts.redact_phi(ans)
    ans, removed = prompts.sanitize_citations(ans, citation_ids(state))
    return {"answer": ans, "phi_redactions": n + ctx_phi, "usage": usage, "citations_removed": removed}


# ---------- Hybrid nodes ----------
@timed("bm25")
def n_bm25(state: S):
    sc = STORE.bm25.get_scores(tok(state["query"]))
    top = np.argsort(-sc)[: max(H(state).top_k * 3, 10)]
    return {"bm25_hits": [(int(i), float(sc[i])) for i in top if sc[i] > 0]}


@timed("dense")
def n_dense(state: S):
    q = embed_texts([state["query"]])[0]
    sc = STORE.emb @ q
    top = np.argsort(-sc)[: max(H(state).top_k * 3, 10)]
    return {"dense_hits": [(int(i), float(sc[i])) for i in top]}


@timed("rrf")
def n_rrf(state: S):
    h = H(state)
    score = {}
    for w, hits in ((1.0, state.get("bm25_hits", [])), (h.dense_weight, state.get("dense_hits", []))):
        for r, (i, _) in enumerate(hits):
            score[i] = score.get(i, 0) + w / (h.rrf_k + r + 1)
    fused = sorted(score.items(), key=lambda x: -x[1])
    return {"fused": fused, "context": fused[: max(h.top_k * 2, 8)]}


@timed("rerank")
def n_rerank(state: S):
    h = H(state)
    cand = state.get("fused", [])[: max(h.top_k * 2, 8)]
    if not cand: return {"context": []}
    ce = rerank_scores(state["query"], [STORE.chunks[i].text for i, _ in cand])
    rrf = [s for _, s in cand]
    norm = lambda xs: [(x - min(xs)) / (max(xs) - min(xs)) if max(xs) > min(xs) else 0.5 for x in xs]
    # The cross-encoder can demote exact-match clauses on long multi-part queries, so blend in the fusion score
    blend = [RERANK_ALPHA * c + (1 - RERANK_ALPHA) * r for c, r in zip(norm(ce), norm(rrf))]
    ranked = sorted(zip([i for i, _ in cand], blend), key=lambda x: -x[1])[: h.top_k]
    top_fused = cand[0][0]                      # the fusion winner is always kept
    if top_fused not in [i for i, _ in ranked]:
        ranked = ranked[:-1] + [(top_fused, blend[0])]
    return {"context": [(i, float(s)) for i, s in ranked]}


def _trim_hybrid(state: S):
    # if rerank bypassed, context is the fused list: trim to top_k
    h = H(state)
    return {"context": state.get("context", [])[: h.top_k]}


# ---------- Graph nodes ----------
@timed("extract_entities")
def n_extract(state: S):
    g = STORE.graph
    seeds = kg.match_entities(g, state["query"])
    usage, warn = {}, []
    if llm.llm_available():
        try:
            more, usage = kg.llm_query_entities(g, state["query"])
            seeds = list(dict.fromkeys(seeds + more))
        except Exception as e:
            log.warning("query entity extraction LLM failed: %s", e)
            warn = [f"Query entity extraction LLM failed ({type(e).__name__}); used string matching only."]
    an = state.get("active_nodes")
    if an is not None: seeds = [s for s in seeds if s in an]
    return {"seeds": seeds, "usage": usage, "warnings": warn}


@timed("traverse")
def n_traverse(state: S):
    h = H(state); g = STORE.graph
    an = set(state["active_nodes"]) if state.get("active_nodes") is not None else None
    ae = set(state["active_edges"]) if state.get("active_edges") is not None else None
    nodes, edges = kg.traverse(g, state.get("seeds", []), h.hop_depth, an, ae)
    idx = {c.id: i for i, c in enumerate(STORE.chunks)}
    score = {}
    # IDF-style hub damping: a node that touches many chunks (e.g. "warfarin") says little about any one of them.
    # Per chunk we keep its BEST node connection plus a small bonus per extra connection, rather than summing every
    # visited node: summing let entity-dense clauses (many nodes in the subgraph) crowd out the clause that answers the query.
    import math
    hub = lambda n: 1.0 / math.log2(2 + len(g.nodes[n]["chunks"]))
    per_chunk = {}
    for n, hop in nodes.items():
        for cid in g.nodes[n]["chunks"]:
            if cid in idx: per_chunk.setdefault(idx[cid], []).append(hub(n) * 2 / (1 + hop))
    for u, v, k in edges:
        for cid in g.edges[u, v, k]["chunks"]:
            if cid in idx: per_chunk.setdefault(idx[cid], []).append(0.3)
    for i, vals in per_chunk.items():
        vals.sort(reverse=True)
        score[i] = vals[0] + 0.1 * min(sum(vals[1:]), 3.0)
    # re-rank graph-linked chunks by query similarity so the right clause surfaces
    if score:
        q = embed_texts([state["query"]])[0]
        for i in score: score[i] += float(STORE.emb[i] @ q) * 2
    hits = sorted(score.items(), key=lambda x: -x[1])
    return {"sub_nodes": nodes, "sub_edges": edges, "graph_hits": hits[: h.top_k * 2]}


@timed("vector")
def n_vector(state: S):
    q = embed_texts([state["query"]])[0]
    sc = STORE.emb @ q
    top = np.argsort(-sc)[: H(state).top_k]
    return {"vec_hits": [(int(i), float(sc[i])) for i in top]}


@timed("merge")
def n_merge(state: S):
    h = H(state)
    # Same context budget as before (top_k + 2), but graph-linked chunks (the multi-hop evidence) get the first
    # ceil(60%) of the slots instead of being interleaved 1:1 with vector hits, which used to push hop-2/3 evidence out.
    cap = h.top_k + 2
    gh, vh = state.get("graph_hits", []), state.get("vec_hits", [])
    g_slots = -(-cap * 3 // 5)
    ordered, seen = [], set()
    for x in gh[:g_slots] + vh + gh[g_slots:]:
        if x[0] not in seen:
            seen.add(x[0]); ordered.append(x)
    return {"context": ordered[:cap]}


def _passthrough_fix_hybrid(state: S):
    return {}


def build_hybrid():
    g = StateGraph(S)
    for n, f in [("route", n_route), ("bm25", n_bm25), ("dense", n_dense), ("rrf", n_rrf), ("rerank", n_rerank),
                 ("guardrail", n_guardrail), ("synthesize", n_synth)]:
        g.add_node(n, f)
    g.add_edge(START, "route")
    g.add_edge("route", "bm25"); g.add_edge("route", "dense")
    g.add_edge(["bm25", "dense"], "rrf")
    g.add_edge("rrf", "rerank"); g.add_edge("rerank", "guardrail"); g.add_edge("guardrail", "synthesize"); g.add_edge("synthesize", END)
    return g.compile()


def build_graphrag():
    g = StateGraph(S)
    for n, f in [("route", n_route), ("extract_entities", n_extract), ("traverse", n_traverse), ("vector", n_vector),
                 ("merge", n_merge), ("guardrail", n_guardrail), ("synthesize", n_synth)]:
        g.add_node(n, f)
    g.add_edge(START, "route")
    g.add_edge("route", "extract_entities"); g.add_edge("route", "vector")
    g.add_edge("extract_entities", "traverse")
    g.add_edge(["traverse", "vector"], "merge")
    g.add_edge("merge", "guardrail"); g.add_edge("guardrail", "synthesize"); g.add_edge("synthesize", END)
    return g.compile()


_APPS = {}


def run_pipeline(mode: str, query: str, area: str, hyper: Hyper, disabled=None, active_nodes=None, active_edges=None):
    if STORE.bm25 is None:
        raise ValueError("No documents indexed. Ingest documents first.")
    app = _APPS.get(mode) or _APPS.setdefault(mode, build_hybrid() if mode == "hybrid" else build_graphrag())
    allowed, ignored = effective_disabled(disabled)
    t = time.perf_counter()
    st = app.invoke({"query": query, "area": area, "mode": mode, "hyper": hyper.model_dump(), "disabled": allowed,
                     "active_nodes": active_nodes, "active_edges": active_edges, "timings": {}, "usage": {}, "trace": [],
                     "warnings": [f"Stage '{x}' cannot be bypassed through the API and was ignored." for x in ignored]})
    total = (time.perf_counter() - t) * 1000
    # with rerank bypassed, `context` holds the fused candidate list: trim to top_k
    ctx = st.get("context", [])[: hyper.top_k + (2 if mode == "graph" else 0)]
    st["context"] = ctx
    st["total_ms"] = total
    return st


def stream_pipeline(mode: str, query: str, area: str, hyper: Hyper, disabled=None, active_nodes=None, active_edges=None):
    """Yields ('stage', trace_dict) as each LangGraph node finishes, then ('state', final_state)."""
    if STORE.bm25 is None:
        raise ValueError("No documents indexed. Ingest documents first.")
    app = _APPS.get(mode) or _APPS.setdefault(mode, build_hybrid() if mode == "hybrid" else build_graphrag())
    allowed, ignored = effective_disabled(disabled)
    init = {"query": query, "area": area, "mode": mode, "hyper": hyper.model_dump(), "disabled": allowed,
            "active_nodes": active_nodes, "active_edges": active_edges, "timings": {}, "usage": {}, "trace": [], "defer_synth": True,
            "warnings": [f"Stage '{x}' cannot be bypassed through the API and was ignored." for x in ignored]}
    final = None
    for kind, data in app.stream(init, stream_mode=["updates", "values"]):
        if kind == "updates":
            for _, out in data.items():
                for t in (out or {}).get("trace", []):
                    yield "stage", t
        else:
            final = data
    ctx = final.get("context", [])[: hyper.top_k + (2 if mode == "graph" else 0)]
    final["context"] = ctx
    yield "state", final
