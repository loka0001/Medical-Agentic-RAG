"""The one place that decides whether a language model is available."""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

GITHUB_MODELS_URL = "https://models.inference.ai.azure.com"


def make_model(temperature: float = 0.0):
    """
    A chat model, or None so callers use their rule-based fallbacks.

    OPENAI_API_KEY uses OpenAI; otherwise GITHUB_TOKEN uses GitHub Models.
    """
    try:
        if os.getenv("OPENAI_API_KEY"):
            return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=temperature, timeout=30)
        if os.getenv("GITHUB_TOKEN"):
            return ChatOpenAI(
                model=os.getenv("GITHUB_MODEL", "gpt-4o"),
                api_key=os.getenv("GITHUB_TOKEN"),
                base_url=GITHUB_MODELS_URL,
                temperature=temperature,
                timeout=30,
            )
    except Exception:
        return None
    return None
