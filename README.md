# MedRAG Lab — Hybrid RAG vs Graph RAG (Healthcare)

LangChain + LangGraph, FastAPI backend, React/Vite frontend (Dia-style UI, light/dark).

## Run
```bash
cp .env.example .env            # add OPENROUTER_API_KEY (and optionally OPENROUTER_MODEL)
python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt
.venv/bin/uvicorn app.main:app --app-dir backend --port 8000
cd frontend && npm install && npm run dev      # http://localhost:5173
```
Open Tab 1 → "Load sample corpus". Without an API key the app runs offline (rule-based graph extraction, extractive answers).

Tests: `.venv/bin/python -m pytest backend/tests -q`
