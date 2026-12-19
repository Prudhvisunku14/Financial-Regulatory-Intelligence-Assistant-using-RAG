"""Minimal Gemini request compatibility for the pinned LangChain 0.2 adapter.

Gemini 3.5 Flash-Lite uses model defaults for sampling. The legacy provider
otherwise serializes candidate_count and sampling fields automatically.
This adapter removes those fields from the actual protobuf request.
"""

from typing import Any, Dict, List, Optional

from langchain_google_genai import ChatGoogleGenerativeAI


class GeminiChatModel(ChatGoogleGenerativeAI):
    """Keep existing RAG behavior while omitting obsolete request parameters."""

    def _prepare_params(
        self,
        stop: Optional[List[str]] = None,
        generation_config: Optional[Dict[str, Any]] = None,
    ) -> Any:
        config = super()._prepare_params(
            stop=stop, generation_config=generation_config
        )
        for field in ("candidate_count", "temperature", "top_p", "top_k"):
            delattr(config, field)
        return config
