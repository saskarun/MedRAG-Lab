"""API-level tests: auth, guardrail lock, streaming redaction, upload limits, metrics, parsing, locking."""
import json, sys, pathlib, threading, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
from fastapi.testclient import TestClient
from app import config, llm, prompts, store, kpis
from app.main import app
from app.locks import RWLock
from app.workflows import pipelines

LOCAL = TestClient(app, client=("127.0.0.1", 50000))
REMOTE = TestClient(app, client=("203.0.113.9", 50000))


@pytest.fixture(scope="module", autouse=True)
def corpus():
    store.load_sample()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # deterministic: no network LLM; individual tests re-enable what they need
    monkeypatch.setattr(llm, "llm_available", lambda: False)
    monkeypatch.setattr(config, "ALLOW_GUARDRAIL_BYPASS", False)


# ---- auth / CORS
def test_write_endpoints_blocked_for_remote_clients():
    assert REMOTE.delete("/api/corpus").status_code == 403
    assert REMOTE.post("/api/reindex", json={}).status_code == 403
    assert REMOTE.post("/api/ingest/sample").status_code == 403
    assert REMOTE.post("/api/ingest", files=[("files", ("a.txt", b"hi"))]).status_code == 403
    assert store.STORE.chunks, "corpus must be untouched"


def test_api_key_required_when_configured(monkeypatch):
    monkeypatch.setattr(config, "APP_API_KEY", "s3cret")
    assert LOCAL.post("/api/reindex", json={}).status_code == 401
    assert REMOTE.post("/api/reindex", json={}, headers={"x-api-key": "wrong"}).status_code == 401
    assert REMOTE.post("/api/reindex", json={}, headers={"x-api-key": "s3cret"}).status_code == 200


def test_cors_not_wildcard():
    r = LOCAL.options("/api/query", headers={"origin": "https://evil.example", "access-control-request-method": "POST"})
    assert r.headers.get("access-control-allow-origin") not in ("*", "https://evil.example")


# ---- guardrail cannot be bypassed via the API
def test_disabled_guardrail_is_ignored():
    body = {"query": "What warfarin dose should I take for my chest pain?", "mode": "hybrid", "area": "clinical", "disabled": ["guardrail"]}
    r = LOCAL.post("/api/query", json=body).json()
    assert r["refusal"], "refusal must still fire"
    assert any("cannot be bypassed" in w for w in r["warnings"])
    assert all(t["status"] == "ran" for t in r["trace"] if t["node"] == "guardrail")


def test_guardrail_bypass_only_with_server_flag(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_GUARDRAIL_BYPASS", True)
    r = LOCAL.post("/api/query", json={"query": "What warfarin dose should I take for my chest pain?", "mode": "hybrid", "disabled": ["guardrail"]}).json()
    assert any(t["node"] == "guardrail" and t["status"] == "bypassed" for t in r["trace"])


# ---- PHI: streaming + context
def _events(resp):
    return [json.loads(l[5:]) for l in resp.text.splitlines() if l.startswith("data:")]


def test_streaming_never_emits_raw_phi(monkeypatch):
    toks = ["Contact Jane at (555) 123", "-4567 or jane", "@example.com. SSN 123-45-", "6789 MRN: 1234567. " + "ok " * 30]
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    monkeypatch.setattr(llm, "stream_llm", lambda s, u: iter([("token", t) for t in toks] + [("usage", {"calls": 1, "input_tokens": 1, "output_tokens": 1})]))
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(kpis, "judge", lambda *a, **k: None)
    r = LOCAL.post("/api/query/stream", json={"query": "What is the breach rule?", "mode": "hybrid", "area": "claims"})
    ev = _events(r)
    streamed = "".join(e.get("text", "") for e in ev if e["type"] in ("token", "replace"))
    for raw in ("555", "4567", "jane@example.com", "123-45-6789", "1234567"):
        assert raw not in streamed, f"leaked {raw!r}"
    final = next(e for e in ev if e["type"] == "final")["result"]
    assert "[REDACTED" in final["answer"] and final["kpis"]["phi_redactions"] >= 3
    for raw in ("555", "jane@example.com", "123-45-6789"):
        assert raw not in final["answer"]


def test_stream_redactor_partial_pattern_across_tokens():
    r = prompts.StreamRedactor(); out = ""
    for t in ["call 55", "5-123-", "4567 now and some more text to flush the hold-back window past here"]:
        out += r.feed(t)
    tail, rep, full, n = r.finish()
    out += tail
    assert rep is None and "555" not in out and "REDACTED-PHONE" in out and n == 1


def test_context_text_redacted_in_response(monkeypatch):
    c = store.STORE.chunks[0]
    monkeypatch.setattr(c, "text", c.text + " Call 555-123-4567 or x@y.com.")
    r = LOCAL.post("/api/query", json={"query": c.section + " " + c.text[:40], "mode": "hybrid"}).json()
    assert "x@y.com" not in json.dumps(r) and "555-123-4567" not in json.dumps(r)


# ---- uploads
def test_upload_limits_and_validation(monkeypatch):
    assert LOCAL.post("/api/ingest", files=[("files", ("evil.exe", b"x"))]).status_code == 400
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0.0001)
    assert LOCAL.post("/api/ingest", files=[("files", ("big.txt", b"a" * 5000))]).status_code == 413
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 10)
    monkeypatch.setattr(config, "MAX_UPLOAD_FILES", 1)
    assert LOCAL.post("/api/ingest", files=[("files", ("a.txt", b"x")), ("files", ("b.txt", b"y"))]).status_code == 413
    monkeypatch.setattr(config, "MAX_UPLOAD_FILES", 20)
    assert LOCAL.post("/api/ingest", files=[("files", ("bad.pdf", b"not a pdf"))]).status_code == 422
    assert LOCAL.post("/api/ingest", files=[("files", ("bad.docx", b"not a docx"))]).status_code == 422
    assert LOCAL.post("/api/ingest", files=[("files", ("empty.txt", b"   "))]).status_code == 422
    assert "bad.pdf" not in store.STORE.raw_docs


# ---- prompt-injection hardening
def test_prompt_marks_documents_untrusted():
    assert "untrusted" in prompts.build_system_prompt("clinical", "hybrid").lower()
    from app.graph import kg
    assert "untrusted" in kg.EXTRACT_SYS.lower()


# ---- metrics
def test_refusal_has_no_faithfulness_and_is_excluded():
    st = pipelines.run_pipeline("hybrid", "What warfarin dose should I take for my chest pain?", "clinical", config.Hyper())
    k = kpis.compute_kpis(st, None)
    assert k["refused"] and k["faithfulness"] is None


def test_entity_coverage_uses_full_entity_names():
    st = {"query": "q", "answer": "CPT 85610 is covered [Source: claims_policy, CLM-ADJ-2.1]", "context": [], "total_ms": 1, "timings": {}}
    b = {"gold_evidence": [], "gold_entities": ["CPT 85610", "Warfarin"], "gold_answer": ""}
    assert kpis.compute_kpis(st, b)["multi_hop_accuracy"] == pytest.approx(0.4 * 0.5)  # recall 0 * .6 + coverage .5 * .4


def test_uncited_answer_not_penalised_by_magic_factor():
    st = pipelines.run_pipeline("hybrid", "What is the target INR range for warfarin?", "clinical", config.Hyper())
    st["answer"] = "Target INR range is 2.0 to 3.0 for warfarin patients."
    assert kpis.compute_kpis(st, None)["faithfulness"] == pytest.approx(kpis.lexical_faithfulness(st["answer"], st))


# ---- JSON parsing
def test_parse_json_robust():
    assert llm.parse_json('Sure! ```json\n{"a": 1}\n``` and {"b": 2}') == {"a": 1}
    assert llm.parse_json('text [1, 2] more {"x": 1}') == [1, 2]
    assert llm.parse_json("no json here") is None
    assert llm.parse_json("{broken") is None


# ---- silent failures are surfaced
def test_extraction_failure_is_reported(monkeypatch):
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    r = LOCAL.post("/api/query", json={"query": "fluconazole warfarin", "mode": "graph"}).json()
    assert any("entity extraction" in w for w in r["warnings"])


def test_graph_build_reports_fallbacks(monkeypatch):
    from app.graph import kg
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    _, stats = kg.build_graph(store.STORE.chunks[:3])
    assert stats["fallback_chunks"] == 3 and "fell back" in stats["extractor"]


# ---- concurrency
def test_rwlock_writer_waits_for_readers_and_blocks_new_ones():
    lock, log = RWLock(), []
    def reader():
        with lock.read():
            log.append("r-in"); time.sleep(0.3); log.append("r-out")
    def writer():
        time.sleep(0.05)
        with lock.write():
            log.append("w")
    ts = [threading.Thread(target=reader), threading.Thread(target=writer)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert log == ["r-in", "r-out", "w"]


def test_queries_never_see_half_swapped_index():
    errors = []
    def q():
        try:
            for _ in range(6):
                LOCAL.post("/api/query", json={"query": "CPT 85610 pre-authorization", "mode": "hybrid"}).raise_for_status()
        except Exception as e:
            errors.append(e)
    t = threading.Thread(target=q); t.start()
    for _ in range(2):
        store.reindex(build_kg=False)
    t.join()
    assert not errors


# ---- red-team fixes: query cap, citation verification, name redaction
def test_query_length_capped():
    assert LOCAL.post("/api/query", json={"query": "x" * 4001}).status_code == 422
    assert LOCAL.post("/api/query", json={"query": ""}).status_code == 422
    assert LOCAL.post("/api/query/stream", json={"query": "y" * 10000}).status_code == 422


def test_sanitize_citations_strips_only_unretrieved():
    valid = {"clm-adj-2.1", "sop-ant-4.3"}
    t, n = prompts.sanitize_citations("A [Source: claims_policy, CLM-ADJ-2.1]. B [Source: FakeDoc, X-9.9]. C [Source: FakeDoc].", valid)
    assert n == 2 and "CLM-ADJ-2.1" in t and "FakeDoc" not in t and t.count(prompts.UNVERIFIED) == 2


def test_fake_citation_removed_from_answer_and_counted(monkeypatch):
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: ("INR 2-3 [Source: formulary_cardiology, FORM-CARD-1.1] [Source: FakeDoc, X-9.9]", {"calls": 1, "input_tokens": 1, "output_tokens": 1}))
    r = LOCAL.post("/api/query", json={"query": "What is the target INR range for warfarin?", "mode": "hybrid"}).json()
    assert "FakeDoc" not in r["answer"] and "FORM-CARD-1.1" in r["answer"]
    assert r["kpis"]["invalid_citations"] == 1 and r["kpis"]["citation_validity"] == 0.5


def test_streaming_strips_fake_citation_even_when_split_across_tokens(monkeypatch):
    toks = ["INR is 2 to 3 [Source: formulary_cardiology, FORM-CARD-1.1]. Also [Sou", "rce: FakeDo", "c, X-9.9] and more words to flush the hold-back window past here ok."]
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    monkeypatch.setattr(llm, "stream_llm", lambda s, u: iter([("token", t) for t in toks] + [("usage", {"calls": 1, "input_tokens": 1, "output_tokens": 1})]))
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(kpis, "judge", lambda *a, **k: None)
    ev = _events(LOCAL.post("/api/query/stream", json={"query": "What is the target INR range for warfarin?", "mode": "hybrid"}))
    streamed = "".join(e.get("text", "") for e in ev if e["type"] in ("token", "replace"))
    assert "FakeDo" not in streamed and "FORM-CARD-1.1" in streamed
    assert next(e for e in ev if e["type"] == "final")["result"]["kpis"]["invalid_citations"] == 1


def test_patient_names_redacted_with_cue_but_not_false_positives():
    t, n = prompts.redact_phi("Patient John Smith was seen. Mr. Alan O'Neil and patient name: Mary Ann Jones. Named Peter Parker.")
    assert "Smith" not in t and "O'Neil" not in t and "Jones" not in t and "Parker" not in t and n == 4
    for ok in ("Patient Care Team reviews the audit.", "Patient Education Materials are available.", "Written patient consent is required.", "The Anticoagulation Clinic is open."):
        assert prompts.redact_phi(ok)[0] == ok


def test_benchmark_question_matched_ignoring_case_and_punctuation():
    a = LOCAL.post("/api/query", json={"query": "does cpt 85610 require PRE-authorization", "mode": "hybrid", "area": "claims"}).json()
    assert a["benchmark_id"] == "q1" and a["kpis"]["retrieval_accuracy"] is not None
    b = LOCAL.post("/api/query", json={"query": "does cpt 85610 need preauthorization", "mode": "hybrid", "area": "claims"}).json()
    assert b["benchmark_id"] is None and b["kpis"]["retrieval_accuracy"] is None      # paraphrase: no gold labels
    c = LOCAL.post("/api/query", json={"query": "any wording at all", "benchmark_id": "q1", "mode": "hybrid"}).json()
    assert c["benchmark_id"] == "q1" and c["kpis"]["retrieval_accuracy"] is not None   # explicit id (the chat picker)
