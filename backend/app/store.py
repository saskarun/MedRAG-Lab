"""Corpus store: loading, chunking, hybrid indexes (BM25 + dense) and knowledge graph. Timed ingestion."""
import re, time, threading
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from . import config
from .config import Hyper
from .embeddings import embed_texts
from .graph.kg import build_graph
from .locks import INDEX_LOCK


def tok(s: str):
    return re.findall(r"[a-z0-9][a-z0-9.\-/]*", s.lower())


@dataclass
class Chunk:
    id: str
    doc: str
    section: str
    text: str


@dataclass
class Store:
    raw_docs: dict = field(default_factory=dict)      # name -> text
    chunks: list = field(default_factory=list)
    bm25: object = None
    emb: np.ndarray = None
    graph: object = None
    timings: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    hyper: Hyper = field(default_factory=Hyper)
    lock: threading.RLock = field(default_factory=threading.RLock)


STORE = Store()
HEAD = re.compile(r"^(Section|Clause)\s+([A-Z0-9][\w.\-]*)\b(.*)$")


def load_file(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        import io
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if ext == ".docx":
        import io, docx
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def chunk_doc(name: str, text: str, size: int):
    """Section-aware chunking: split on Section/Clause headings, then by word window (15% overlap)."""
    doc = Path(name).stem
    title = text.strip().splitlines()[0][:80] if text.strip() else doc
    secs, cur_id, cur = [], "intro", []
    for line in text.splitlines():
        m = HEAD.match(line.strip())
        if m:
            if cur: secs.append((cur_id, cur))
            cur_id, cur = m.group(2), [line]
        else:
            cur.append(line)
    if cur: secs.append((cur_id, cur))
    out = []
    for sid, lines in secs:
        words = " ".join(lines).split()
        if not words: continue
        step = max(1, int(size * 0.85))
        for i, s in enumerate(range(0, len(words), step)):
            w = words[s:s + size]
            sec = sid if i == 0 else f"{sid}#{i+1}"
            out.append(Chunk(f"{doc}:{sec}", title if False else doc, sec, " ".join(w)))
            if s + size >= len(words): break
    return out


def reindex(hyper: Hyper | None = None, build_kg: bool = True):
    """Builds the whole index into locals (slow, outside the query lock), then swaps it in atomically."""
    s = STORE
    with s.lock:                                     # one build at a time; also guards raw_docs
        h = hyper or s.hyper
        docs = dict(s.raw_docs)
        t0 = time.perf_counter()
        chunks = [c for n, t in docs.items() for c in chunk_doc(n, t, h.chunk_size)]
        t_chunk = time.perf_counter() - t0
        if not chunks:
            with INDEX_LOCK.write():
                s.hyper, s.chunks, s.bm25, s.emb, s.graph, s.stats, s.timings = h, [], None, None, None, {}, {}
            return s.stats
        t1 = time.perf_counter()
        bm25 = BM25Okapi([tok(c.text + " " + c.section) for c in chunks])
        t_bm25 = time.perf_counter() - t1
        t2 = time.perf_counter()
        emb = embed_texts([c.text for c in chunks])
        t_emb = time.perf_counter() - t2
        hybrid_total = t_chunk + t_bm25 + t_emb
        timings = {"chunking_s": t_chunk, "bm25_index_s": t_bm25, "embedding_s": t_emb, "hybrid_index_s": hybrid_total}
        graph, stats = s.graph, {**s.stats, "docs": len(docs), "chunks": len(chunks)}
        if build_kg:
            t3 = time.perf_counter()
            graph, kstats = build_graph(chunks)
            t_kg = time.perf_counter() - t3
            timings["graph_build_s"] = t_kg
            timings["graph_total_s"] = hybrid_total + t_kg
            stats = {"docs": len(docs), "chunks": len(chunks), "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
                     "chunks_per_s": len(chunks) / max(hybrid_total, 1e-6), **kstats}
        with INDEX_LOCK.write():                      # waits for in-flight queries, blocks new ones only for the swap
            s.hyper, s.chunks, s.bm25, s.emb, s.graph, s.timings, s.stats = h, chunks, bm25, emb, graph, timings, stats
        return stats


def add_documents(docs: dict, hyper: Hyper | None = None):
    with STORE.lock:
        STORE.raw_docs.update(docs)
        return reindex(hyper)


def clear_corpus():
    with STORE.lock:
        STORE.raw_docs.clear()
        return reindex()


def load_sample():
    docs = {p.name: p.read_text() for p in sorted(config.SAMPLE_DIR.glob("*.txt"))}
    return add_documents(docs)
