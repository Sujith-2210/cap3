"""LLM gateway (LiteLLM): primary model, fallback model and embeddings shared by every agent."""
import os
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.globals import set_llm_cache
from langchain_community.cache import SQLiteCache
from langchain_litellm import ChatLiteLLM, LiteLLMEmbeddings

from common.config import ROOT_DIR, get_persona

load_dotenv()

# Same documents + same prompt -> the same saved answer, so re-validating a patient gives the same result.
# (Delete data/llm_cache.db to force fresh LLM answers.)
_cache_db = ROOT_DIR / "data/llm_cache.db"
_cache_db.parent.mkdir(parents=True, exist_ok=True)
set_llm_cache(SQLiteCache(database_path=str(_cache_db)))

api_key = os.getenv("FOUNDATION_MODEL_API_KEY")
base_url = os.getenv("LLM_BASE_URL")  # your LiteLLM proxy / gateway

PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "global.anthropic.claude-haiku-5-5")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gpt-5.4-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
# "openai/" = talk to an OpenAI-compatible LiteLLM proxy using the model names above.
# Set LITELLM_MODEL_PREFIX= (empty) if the names already carry a provider prefix.
PREFIX = os.getenv("LITELLM_MODEL_PREFIX", "openai/")

# optional: LLM_TEMPERATURE=0 in .env for more repeatable answers (only if your models accept it)
temperature = os.getenv("LLM_TEMPERATURE")
extra = {"temperature": float(temperature)} if temperature else {}


def _chat(model: str) -> ChatLiteLLM:
    return ChatLiteLLM(model=PREFIX + model, api_key=api_key, api_base=base_url, **extra)


primary_llm = _chat(PRIMARY_MODEL)
fallback_llm = _chat(FALLBACK_MODEL)
embeddings = LiteLLMEmbeddings(model=PREFIX + EMBEDDING_MODEL, api_key=api_key, api_base=base_url)


def _structured(model, schema):
    """Chat model -> Pydantic object. Raises if the model did not return structured output
    (LangChain would silently return None), so that the fallback model is tried."""
    chain = model.with_structured_output(schema, method="function_calling", include_raw=True)

    def check(out):
        if out["parsed"] is None:
            raw = out["raw"]
            raise ValueError(f"{model.model} returned no structured output. "
                             f"text={str(raw.content)[:300]!r} tool_calls={raw.tool_calls} "
                             f"parsing_error={out['parsing_error']}")
        return out["parsed"]

    return chain | RunnableLambda(check)


def ask(schema, persona: str, user_text: str):
    """System prompt (persona) + user message -> validated Pydantic object.
    If the primary model fails (error or no structured output) the fallback model answers instead."""
    messages = [SystemMessage(content=get_persona(persona)), HumanMessage(content=user_text)]
    chain = _structured(primary_llm, schema).with_fallbacks([_structured(fallback_llm, schema)])
    return chain.invoke(messages)


def ask_text(persona: str, user_text: str) -> str:
    """Same as ask() but returns plain text."""
    messages = [SystemMessage(content=get_persona(persona)), HumanMessage(content=user_text)]
    return primary_llm.with_fallbacks([fallback_llm]).invoke(messages).content
