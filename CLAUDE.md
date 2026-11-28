# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

MedRAG Lab: a FastAPI + LangChain/LangGraph app that builds and benchmarks two RAG pipelines (Hybrid: BM25 + dense + RRF + cross-encoder; Graph: LLM-extracted knowledge graph + vector) over healthcare documents, with a React/Vite UI. `case_study.md` is the spec; the 4 hyperparameters / 4 KPIs tables were missing from it, so the ones in `app/config.py` (`Hyper`) and `app/kpis.py` are our own choices.

## Commands

```bash
# backend (venv lives at repo root: .venv). The server does NOT auto-reload.
.venv/bin/uvicorn app.main:app --app-dir backend --port 8000
# frontend (Vite proxies /api -> :8000)
cd frontend && npm run dev            # http://localhost:5173
cd frontend && npx tsc -b && npm run build   # typecheck + build (no linter configured)

# tests (~2 min: loads the embedding + cross-encoder models and builds indexes)
.venv/bin/python -m pytest backend/tests -q
.venv/bin/python -m pytest backend/tests/test_security.py -q -k "streaming"   # single test

# tools (all read-only against your running server; they build their own in-process index)
.venv/bin/python backend/tools/retrieval_diag.py --offline [--topk N --hop N --chunk N]   # per-stage recall; --offline skips LLM calls
.venv/bin/python backend/tools/red_team.py [--no-llm] [--only auth,phi] [--list]          # 28 adversarial attacks; exit 1 if high/critical succeeds
```

Config is read from `.env` (copy `.env.example`): `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, plus optional `APP_API_KEY`, `CORS_ORIGINS`, `MAX_UPLOAD_MB`, `ALLOW_GUARDRAIL_BYPASS`, `PRICE_IN_PER_M`/`PRICE_OUT_PER_M`. Without a key the app runs offline (rule-based graph extraction, extractive answers).

## Operational gotchas

- The corpus, indexes and graph live **in memory** (`store.STORE`). Restarting uvicorn empties them: re-run `POST /api/ingest/sample` (Tab 1 "Load sample corpus"; ~26 LLM extraction calls with a key).
- Restart with `kill $(pgrep -f "bin/uvicorn" | head -1)`. Do not `pkill -f "uvicorn app.main"`: the pattern matches the invoking shell and kills it.
- Write endpoints (`/api/ingest*`, `/api/reindex`, `DELETE /api/corpus`) accept only loopback clients unless `APP_API_KEY` is set (then `X-API-Key` is required). Tests use `TestClient(app, client=("127.0.0.1", ...))` vs `("203.0.113.9", ...)` to exercise both.
- Models are downloaded on first use (sentence-transformers). If unavailable, `embeddings.py` silently falls back to hashing embeddings / lexical rerank.

## Architecture

**Request path** (`backend/app/main.py` -> `workflows/pipelines.py`): `/api/query`, `/api/query/stream` (SSE) and `/api/compare` all call `run_pipeline` / `stream_pipeline`, which invoke a compiled LangGraph per mode (`build_hybrid`, `build_graphrag`, cached in `_APPS`). Every node is wrapped by `@timed(name)`, which provides per-stage latency, the `trace` the UI shows, and **bypass**: a node whose name is in `state["disabled"]` becomes a no-op. Tab 3 (Workflow) drives that list. Hybrid: `route -> [bm25 ∥ dense] -> rrf -> rerank -> guardrail -> synthesize`. Graph: `route -> [extract_entities -> traverse] ∥ vector -> merge -> guardrail -> synthesize`.

**Streaming** is split across two files: the graph runs with `defer_synth=True`, so `n_synth` only builds the prompt (`state["synth_prompt"]`); `main._stream` then streams the LLM itself and runs `prompts.StreamRedactor` over the tokens so PHI redaction and citation verification happen *before* text leaves the server (it holds back ~40 chars and never cuts inside an unfinished `[Source: ...]`). Anything that post-processes answers must be applied in both `n_synth` (non-stream) and `_stream`.

**Index** (`store.py`): `reindex()` builds chunks + BM25 + embeddings + graph into locals, then swaps them in under `locks.INDEX_LOCK` (write). Queries, `/compare` and the benchmark hold the read lock for their whole duration. Chunking is section-aware (splits on `Section X` / `Clause X` headings; `section` ids like `CLM-ADJ-2.1` are what gold evidence and citations refer to).

**Graph** (`graph/kg.py`): NetworkX `MultiDiGraph`; nodes keyed by normalised label, each node/edge carries the chunk ids it came from. Extraction is per chunk via the LLM (threaded) with a per-chunk rule-based fallback (counted in `fallback_chunks`). `match_entities` finds query seeds (labels, `ALIASES`, stemmed token match); `traverse` is an undirected BFS limited by `hop_depth` and by the UI's active node/edge sets. Graph chunk scoring in `n_traverse` uses best-connection + hub damping (summing every node let entity-dense clauses crowd out answers); `n_merge` gives graph hits 60% of the same `top_k+2` budget.

**Guardrails** (`prompts.py`): CO-STAR system prompt built per practice area (`clinical|privacy|claims`); regex refusal patterns (`check_refusal`, best-effort); `redact_phi` (SSN/phone/email/MRN/DOB + cue-based patient names; bare names are not detected); `sanitize_citations` replaces any `[Source: ...]` that doesn't reference a retrieved section/node. `pipelines.effective_disabled` strips `guardrail` from client-supplied bypass lists unless `ALLOW_GUARDRAIL_BYPASS=1`. Retrieved text and graph relations are wrapped in `<document>` / `<graph>` tags and declared untrusted in the prompt.

**Metrics** (`kpis.py`, `eval.py`): `compute_kpis` takes the final state plus an optional benchmark entry. Accuracy metrics (recall, nDCG, multi-hop...) need **gold evidence**, which exists only for `backend/data/benchmark.json` questions (matched by explicit `benchmark_id` or normalised question text); free-form questions get `None` for them by design. Refused answers have `faithfulness=None` (excluded from averages). `eval.run_benchmark` repeats each question for latency percentiles and `compare_modes` does a paired bootstrap CI (the benchmark is small; the UI says when a gap isn't significant).

**Frontend** (`frontend/src`): `state.tsx` holds everything shared across the 5 tabs (mode, area, hyperparameters, bypassed stages, deselected KG nodes/edges, last result per mode, benchmark results); `queryBody()` is the single place that turns that state into an API request. `api.ts` has the SSE reader for `/api/query/stream`. Tab 2 uses `react-force-graph-3d` and falls back to a Canvas2D sphere (`components/SphereCanvas.tsx`) when WebGL is unavailable. Each tab is wrapped in an `ErrorBoundary`; theme is `data-theme` on `<html>` via CSS variables in `theme.css` (`?theme=dark` and `#graph|#flow|#kpi|#cmp` URL hints work for screenshots).

## Project agents (`.claude/agents/`)

`code-review-triage` (risk-ranks files, routes review passes), `retrieval-triage` (finds which stage loses gold evidence; runs `retrieval_diag.py`), `red-team` (runs `red_team.py`, confirms exploits in code). All are read-only. New agent files are only picked up by a new session.
