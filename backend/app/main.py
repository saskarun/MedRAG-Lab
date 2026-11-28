import asyncio, hmac, json, logging, os, time
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from . import config, llm, prompts, store as st_mod
from .locks import INDEX_LOCK
from .config import Hyper
from .embeddings import backend_info
from .workflows import pipelines
from .kpis import compute_kpis
from .eval import run_benchmark, load_bench, run_one, overall

app = FastAPI(title="Hybrid RAG vs Graph RAG - Healthcare")
log = logging.getLogger("api")
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST", "DELETE"], allow_headers=["content-type", "x-api-key"])


def require_write_access(request: Request):
    """Write endpoints (ingest / reindex / delete) cost money and mutate shared state.
    With APP_API_KEY set: the X-API-Key header must match, from any host.
    Without it: only loopback clients are allowed (local single-user lab use)."""
    key = config.APP_API_KEY
    if key:
        if not hmac.compare_digest(request.headers.get("x-api-key", ""), key):
            raise HTTPException(401, "Missing or invalid X-API-Key")
    elif (request.client.host if request.client else "") not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "Write endpoints are restricted to localhost. Set APP_API_KEY to enable remote access.")
STORE = st_mod.STORE


class QueryReq(BaseModel):
    query: str = Field(min_length=1, max_length=4000)   # bounds LLM/embedding cost per request
    mode: str = "hybrid"
    area: str = "clinical"
    hyper: Hyper = Field(default_factory=Hyper)
    disabled: list[str] = []
    active_nodes: Optional[list[str]] = None
    active_edges: Optional[list[str]] = None
    benchmark_id: Optional[str] = None


class IndexReq(BaseModel):
    hyper: Hyper = Field(default_factory=Hyper)


def _norm_q(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())     # ignore case, punctuation, hyphens, spacing


def _bench(req: QueryReq):
    """Gold labels exist only for benchmark questions: match by explicit id, else by the question text (normalised)."""
    if req.benchmark_id:
        return next((q for q in load_bench() if q["id"] == req.benchmark_id), None)
    n = _norm_q(req.query)
    return next((q for q in load_bench() if _norm_q(q["question"]) == n), None)


def _serialize(st, kp):
    g = STORE.graph
    ctx = []
    for i, s in st.get("context", []):
        c = STORE.chunks[i]
        ctx.append({"id": c.id, "doc": c.doc, "section": c.section, "text": prompts.redact_phi(c.text)[0], "score": s})
    sub = None
    if st["mode"] == "graph" and g is not None:
        sub = {"nodes": list(st.get("sub_nodes", {}).keys()), "seeds": st.get("seeds", []),
               "edges": [st_mod_edge(u, v, k) for u, v, k in st.get("sub_edges", [])]}
    return {"mode": st["mode"], "answer": st.get("answer", ""), "refusal": st.get("refusal"), "context": ctx,
            "subgraph": sub, "trace": st.get("trace", []), "warnings": st.get("warnings", []), "kpis": kp}


def st_mod_edge(u, v, k): return f"{u}|{v}|{k}"


def _run(req: QueryReq, mode: str):
    with INDEX_LOCK.read():          # the index can't be swapped mid-query
        st = pipelines.run_pipeline(mode, req.query, req.area, req.hyper, req.disabled, req.active_nodes, req.active_edges)
        b = _bench(req)
        res = _serialize(st, compute_kpis(st, b))
        res["benchmark_id"] = b["id"] if b else None
        return res


@app.get("/api/status")
def status():
    return {"llm": llm.llm_available(), "model": config.OPENROUTER_MODEL, **backend_info(), "stats": STORE.stats,
            "timings": STORE.timings, "docs": list(STORE.raw_docs), "hyper": STORE.hyper.model_dump(),
            "areas": {k: v["label"] for k, v in prompts.AREAS.items()}}


@app.post("/api/ingest/sample", dependencies=[Depends(require_write_access)])
def ingest_sample():
    return {"stats": st_mod.load_sample(), "timings": STORE.timings}


@app.post("/api/ingest", dependencies=[Depends(require_write_access)])
async def ingest(files: list[UploadFile] = File(...)):
    if len(files) > config.MAX_UPLOAD_FILES:
        raise HTTPException(413, f"Too many files (max {config.MAX_UPLOAD_FILES})")
    limit = int(config.MAX_UPLOAD_MB * 1024 * 1024)
    docs = {}
    for f in files:
        name = (f.filename or "upload").replace("\\", "/").split("/")[-1]
        if os.path.splitext(name)[1].lower() not in config.ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file type: {name} (allowed: PDF, DOCX, TXT)")
        data = await f.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"{name} exceeds {config.MAX_UPLOAD_MB:g} MB")
        try:
            text = await asyncio.to_thread(st_mod.load_file, name, data)   # parsing off the event loop
        except Exception as e:
            log.warning("could not parse %s: %s", name, e)
            raise HTTPException(422, f"Could not read {name}: not a valid {os.path.splitext(name)[1][1:].upper()} file")
        if not text.strip():
            raise HTTPException(422, f"{name} contains no extractable text")
        docs[name] = text
    stats = await asyncio.to_thread(st_mod.add_documents, docs)
    return {"stats": stats, "timings": STORE.timings}


@app.post("/api/reindex", dependencies=[Depends(require_write_access)])
async def reindex(req: IndexReq):
    stats = await asyncio.to_thread(st_mod.reindex, req.hyper)
    return {"stats": stats, "timings": STORE.timings}


@app.delete("/api/corpus", dependencies=[Depends(require_write_access)])
def clear():
    st_mod.clear_corpus()
    return {"ok": True}


@app.get("/api/graph")
def graph():
    g = STORE.graph
    if g is None: return {"nodes": [], "links": []}
    return {"nodes": [{"id": n, "label": d["label"], "type": d["type"], "chunks": d["chunks"], "degree": g.degree(n)} for n, d in g.nodes(data=True)],
            "links": [{"id": st_mod_edge(u, v, k), "source": u, "target": v, "relation": d["relation"], "chunks": d["chunks"]} for u, v, k, d in g.edges(keys=True, data=True)]}


WORKFLOWS = {
    "hybrid": {"nodes": [("route", "Query Router"), ("bm25", "BM25 Sparse Search"), ("dense", "Dense Vector Search"), ("rrf", "RRF Fusion"),
                         ("rerank", "Cross-Encoder Reranker"), ("guardrail", "Guardrail Check"), ("synthesize", "Synthesizer")],
               "edges": [("route", "bm25"), ("route", "dense"), ("bm25", "rrf"), ("dense", "rrf"), ("rrf", "rerank"), ("rerank", "guardrail"), ("guardrail", "synthesize")]},
    "graph": {"nodes": [("route", "Query Router"), ("extract_entities", "Query Entity Extraction"), ("traverse", "Cypher-style Traversal (1-3 hops)"),
                        ("vector", "Vector Chunk Search"), ("merge", "Subgraph + Chunk Merge"), ("guardrail", "Guardrail Check"), ("synthesize", "Synthesizer")],
              "edges": [("route", "extract_entities"), ("route", "vector"), ("extract_entities", "traverse"), ("traverse", "merge"), ("vector", "merge"), ("merge", "guardrail"), ("guardrail", "synthesize")]},
}


@app.get("/api/workflow")
def workflow():
    return {k: {"nodes": [{"id": i, "label": l} for i, l in v["nodes"]], "edges": [{"id": f"{a}->{b}", "source": a, "target": b} for a, b in v["edges"]]} for k, v in WORKFLOWS.items()}


def _guard(req):
    if req.mode not in ("hybrid", "graph"): raise HTTPException(400, "mode must be hybrid|graph")
    if STORE.bm25 is None: raise HTTPException(400, "No documents indexed. Ingest documents first.")


@app.post("/api/query")
async def query(req: QueryReq):
    _guard(req)
    return await asyncio.to_thread(_run, req, req.mode)


@app.post("/api/compare")
async def compare(req: QueryReq):
    _guard(req)
    h, g = await asyncio.gather(asyncio.to_thread(_run, req, "hybrid"), asyncio.to_thread(_run, req, "graph"))
    return {"hybrid": h, "graph": g, "benchmark": _bench(req)}


class BenchReq(BaseModel):
    hyper: Hyper = Field(default_factory=Hyper)
    repeats: int = Field(3, ge=1, le=20)


@app.post("/api/benchmark")
async def benchmark(req: BenchReq):
    if STORE.bm25 is None: raise HTTPException(400, "No documents indexed.")
    def go():
        with INDEX_LOCK.read():
            return run_benchmark(req.hyper, req.repeats)
    return await asyncio.to_thread(go)


@app.get("/api/benchmark/questions")
def questions():
    return load_bench()


def _sse(obj) -> str:
    return "data: " + json.dumps(obj) + "\n\n"


def _stream(req: QueryReq):
    t0 = time.perf_counter()
    ttft = None
    try:
        with INDEX_LOCK.read():
            st = None
            for kind, data in pipelines.stream_pipeline(req.mode, req.query, req.area, req.hyper, req.disabled, req.active_nodes, req.active_edges):
                if kind == "stage":
                    yield _sse({"type": "stage", **data})
                else:
                    st = data
            prompt = st.get("synth_prompt")
            guard_on = "guardrail" not in st.get("disabled", [])
            if prompt:  # stream the synthesis LLM call; PHI is redacted BEFORE any text leaves the server
                ts, usage = time.perf_counter(), {}
                valid = pipelines.citation_ids(st)
                clean = (lambda t: prompts.sanitize_citations(prompts.redact_phi(t)[0], valid)[0]) if guard_on else \
                        (lambda t: prompts.sanitize_citations(t, valid)[0])
                red = prompts.StreamRedactor(clean)      # redacts PHI and strips unverified citations BEFORE emitting
                raw, warn = "", []
                try:
                    for k, v in llm.stream_llm(*prompt):
                        if k == "token":
                            raw += v
                            out = red.feed(v) if red else v
                            if out:
                                if ttft is None: ttft = (time.perf_counter() - t0) * 1000
                                yield _sse({"type": "token", "text": out})
                        else:
                            usage = v
                except Exception as e:
                    log.warning("LLM stream interrupted: %s", e)
                    msg = "\n\n(Answer interrupted: the language model connection failed.)"
                    raw += msg
                    if red: red.feed(msg)
                    else: yield _sse({"type": "token", "text": msg})
                    warn.append(f"LLM stream interrupted ({type(e).__name__}); answer is incomplete.")
                n = 0
                if red:
                    tail, replace, text, n = red.finish()
                    if tail: yield _sse({"type": "token", "text": tail})
                    if replace is not None: yield _sse({"type": "replace", "text": replace})
                else:
                    text = raw
                st["citations_removed"] = prompts.sanitize_citations(prompts.redact_phi(raw)[0] if guard_on else raw, valid)[1]
                st["answer"], st["phi_redactions"] = text, st.get("phi_redactions", 0) + n
                st["warnings"] = (st.get("warnings") or []) + warn
                st["usage"] = {**(st.get("usage") or {}), **{k: (st.get("usage") or {}).get(k, 0) + usage.get(k, 0) for k in ("calls", "input_tokens", "output_tokens")}}
                st["timings"]["synthesize"] = st["timings"].get("synthesize", 0) + (time.perf_counter() - ts) * 1000
            else:  # refusal / empty retrieval / offline fallback: answer is already final (and already redacted)
                yield _sse({"type": "token", "text": st.get("answer", "")})
            st["total_ms"] = (time.perf_counter() - t0) * 1000
            b = _bench(req)
            res = _serialize(st, compute_kpis(st, b))
            res["benchmark_id"] = b["id"] if b else None
            res["kpis"]["ttft_ms"] = ttft if ttft is not None else st["total_ms"]
            yield _sse({"type": "final", "result": res})
    except ValueError as e:      # expected user-facing errors (e.g. no documents indexed)
        yield _sse({"type": "error", "message": str(e)})
    except Exception:
        log.exception("stream failed")
        yield _sse({"type": "error", "message": "The query failed. Check the server log for details."})


@app.post("/api/query/stream")
def query_stream(req: QueryReq):
    _guard(req)
    return StreamingResponse(_stream(req), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
