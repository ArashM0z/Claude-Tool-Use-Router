"""Provider-agnostic tool-use router for LLM APIs.

Define a tool once with a Pydantic schema, then dispatch the same tool
call to Anthropic Claude, OpenAI Chat, or AWS Bedrock without changing the
calling code.
"""

from tools_router.registry import ToolRegistry, ToolSpec
from tools_router.router import Router, ToolCallResult

__all__ = ["ToolSpec", "ToolRegistry", "Router", "ToolCallResult"]
__version__ = "0.3.0"
