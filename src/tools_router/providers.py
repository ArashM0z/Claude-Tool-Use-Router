"""Provider-specific request/response shims for tool use.

These functions are thin wrappers around the provider SDKs and only run
when the corresponding extra is installed. The SDKs themselves are
imported lazily so the package is usable with just the core dependencies.
"""
from __future__ import annotations

from typing import Any

from tools_router.registry import ToolRegistry
from tools_router.router import Router, ToolCallRequest


def parse_anthropic_tool_calls(message: Any) -> list[ToolCallRequest]:
    """Extract ``tool_use`` blocks from a Claude `Message` response."""
    out: list[ToolCallRequest] = []
    for block in getattr(message, "content", []):
        if getattr(block, "type", None) == "tool_use":
            out.append(ToolCallRequest(
                name=block.name,
                arguments=block.input or {},
                call_id=block.id,
            ))
    return out


def format_anthropic_tool_results(results: list) -> list[dict]:
    """Build the ``tool_result`` content blocks for the next user turn."""
    return [
        {"type": "tool_result", "tool_use_id": r.call_id,
         "content": r.content, "is_error": r.is_error}
        for r in results
    ]


def parse_openai_tool_calls(choice: Any) -> list[ToolCallRequest]:
    """Extract function calls from an OpenAI ChatCompletion choice."""
    import json
    out: list[ToolCallRequest] = []
    msg = choice.message
    for tc in getattr(msg, "tool_calls", None) or []:
        out.append(ToolCallRequest(
            name=tc.function.name,
            arguments=json.loads(tc.function.arguments or "{}"),
            call_id=tc.id,
        ))
    return out


def format_openai_tool_results(results: list) -> list[dict]:
    return [
        {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
        for r in results
    ]


def parse_bedrock_tool_calls(response: dict) -> list[ToolCallRequest]:
    out: list[ToolCallRequest] = []
    msg = (response.get("output", {}).get("message", {}))
    for block in msg.get("content", []):
        if "toolUse" in block:
            tu = block["toolUse"]
            out.append(ToolCallRequest(
                name=tu["name"], arguments=tu.get("input", {}),
                call_id=tu.get("toolUseId"),
            ))
    return out


def format_bedrock_tool_results(results: list) -> list[dict]:
    return [
        {"toolResult": {"toolUseId": r.call_id,
                        "content": [{"text": r.content}],
                        "status": "error" if r.is_error else "success"}}
        for r in results
    ]


def make_router(registry: ToolRegistry) -> Router:
    return Router(registry)
