"""
LLM and embedding provider factory — supports OpenAI and Google Gemini.
"""

import os
from typing import Literal, Optional

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

Provider = Literal["openai", "gemini"]

OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
OPENAI_DEFAULT_EMBEDDING = "text-embedding-3-small"
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
GEMINI_DEFAULT_EMBEDDING = "models/gemini-embedding-001"


def resolve_api_key(provider: Provider, api_key: Optional[str] = None) -> str:
    """Return API key from argument or environment."""
    if api_key:
        return api_key

    env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    key = os.getenv(env_var, "")
    if not key:
        raise ValueError(
            f"{'Gemini' if provider == 'gemini' else 'OpenAI'} API key not found. "
            f"Set {env_var} in your .env file or enter it in the sidebar."
        )
    return key


def create_embeddings(
    provider: Provider,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Embeddings:
    """Create an embeddings client for the selected provider."""
    key = resolve_api_key(provider, api_key)

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=model or GEMINI_DEFAULT_EMBEDDING,
            google_api_key=key,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=model or OPENAI_DEFAULT_EMBEDDING,
        openai_api_key=key,
    )


def create_chat_model(
    provider: Provider,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.1,
) -> BaseChatModel:
    """Create a chat model for the selected provider."""
    key = resolve_api_key(provider, api_key)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or GEMINI_DEFAULT_MODEL,
            google_api_key=key,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model or OPENAI_DEFAULT_MODEL,
        openai_api_key=key,
        temperature=temperature,
    )