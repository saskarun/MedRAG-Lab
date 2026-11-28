"""LLM access through OpenRouter (OpenAI-compatible). Falls back to offline heuristics without a key."""
import json, re
from functools import lru_cache
from . import config


def llm_available() -> bool:
    return bool(config.OPENROUTER_API_KEY)


@lru_cache(maxsize=1)
def get_llm():
    if not llm_available():
        return None
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=config.OPENROUTER_MODEL, api_key=config.OPENROUTER_API_KEY,
                      base_url="https://openrouter.ai/api/v1", temperature=0, timeout=60, max_retries=2)


def call_llm(system: str, user: str):
    """Returns (text, usage dict). Raises if no LLM configured."""
    llm = get_llm()
    if llm is None:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    from langchain_core.messages import SystemMessage, HumanMessage
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    um = getattr(r, "usage_metadata", None) or {}
    return r.content, {"input_tokens": um.get("input_tokens", 0), "output_tokens": um.get("output_tokens", 0), "calls": 1}


def parse_json(text: str):
    """Returns the first complete JSON object/array found in text (tolerates prose and code fences), else None."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text or ""):
        try:
            return dec.raw_decode(text[m.start():])[0]
        except ValueError:
            continue
    return None


def stream_llm(system: str, user: str):
    """Yields ('token', text) chunks, then ('usage', dict). Raises if no LLM configured."""
    llm = get_llm()
    if llm is None:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    from langchain_core.messages import SystemMessage, HumanMessage
    usage = {}
    for ch in llm.stream([SystemMessage(content=system), HumanMessage(content=user)]):
        c = ch.content
        if isinstance(c, list):
            c = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
        if c:
            yield "token", c
        um = getattr(ch, "usage_metadata", None)
        if um:
            usage = um
    yield "usage", {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0), "calls": 1}
