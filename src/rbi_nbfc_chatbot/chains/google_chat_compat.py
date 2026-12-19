"""Minimal Gemini request compatibility for the pinned LangChain 0.2 adapter.

Gemini 3.5 Flash-Lite uses model defaults for sampling. The legacy provider
otherwise serializes candidate_count and sampling fields automatically.
This adapter removes those fields from the actual protobuf request.

It also joins multi-part responses. Gemini can return one answer as several
text parts (sometimes split mid-token); LangChain 0.2 keeps only the first
part, which silently truncated answers.
"""

from typing import Any, Dict, List, Optional

from langchain_core.outputs import ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI


def join_content_parts(content: Any) -> Any:
    """Join a list of Gemini text parts into one string; pass strings through."""
    if not isinstance(content, list):
        return content
    return "".join(
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in content
        if isinstance(part, (str, dict))
    )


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

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        result = super()._generate(*args, **kwargs)
        for generation in result.generations:
            joined = join_content_parts(generation.message.content)
            if joined is not generation.message.content:
                generation.message.content = joined
                generation.text = joined
        return result
