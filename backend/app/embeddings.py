"""Local embeddings + cross-encoder with deterministic hashing/lexical fallbacks if models can't be downloaded."""
import re, hashlib, logging
from functools import lru_cache
import numpy as np
from . import config

log = logging.getLogger("emb")
DIM = 512


@lru_cache(maxsize=1)
def _st():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(config.EMBED_MODEL)
    except Exception as e:
        log.warning("Embedding model unavailable (%s); using hashing fallback", e)
        return None


@lru_cache(maxsize=1)
def _ce():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(config.RERANK_MODEL)
    except Exception as e:
        log.warning("Cross-encoder unavailable (%s); using lexical fallback", e)
        return None


def backend_info():
    return {"embedder": "sentence-transformers" if _st() else "hashing-fallback",
            "reranker": "cross-encoder" if _ce() else "lexical-fallback"}


def _hash_embed(texts):
    M = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        w = re.findall(r"[a-z0-9]+", t.lower())
        for g in w + [a + "_" + b for a, b in zip(w, w[1:])]:
            M[i, int(hashlib.md5(g.encode()).hexdigest(), 16) % DIM] += 1.0
    n = np.linalg.norm(M, axis=1, keepdims=True); n[n == 0] = 1
    return M / n


def embed_texts(texts):
    m = _st()
    if m is None:
        return _hash_embed(texts)
    return np.asarray(m.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def rerank_scores(query, passages):
    m = _ce()
    if m is not None:
        return [float(x) for x in m.predict([(query, p) for p in passages])]
    q = set(re.findall(r"[a-z0-9.\-]+", query.lower()))
    return [len(q & set(re.findall(r"[a-z0-9.\-]+", p.lower()))) / (len(q) or 1) for p in passages]
