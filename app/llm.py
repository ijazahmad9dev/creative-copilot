from __future__ import annotations

from .config import cfg


def get_chat_model():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=cfg().llm_model, google_api_key=cfg().google_api_key,
                                  temperature=0, max_retries=3)
