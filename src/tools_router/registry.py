"""Tool registry: define a tool once, dispatch anywhere."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolSpec:
    """A single tool definition.

    Attributes:
        name: stable identifier used in tool-call results.
        description: one-line description shown to the model.
        input_model: Pydantic model describing the JSON parameters.
        handler: synchronous Python callable invoked with the validated
            arguments; its return value is JSON-serialised as the tool's
            result content.
    """

    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[..., Any]

    def to_anthropic(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
        }

    def to_openai(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }

    def to_bedrock(self) -> dict:
        """Bedrock Converse API tool format."""
        return {
            "toolSpec": {
                "name": self.name,
                "description": self.description,
                "inputSchema": {
                    "json": self.input_model.model_json_schema(),
                },
            },
        }

    def invoke(self, raw_kwargs: dict) -> Any:
        validated = self.input_model(**raw_kwargs)
        return self.handler(**validated.model_dump())


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def export(self, provider: str) -> list[dict]:
        if provider == "anthropic":
            return [t.to_anthropic() for t in self._tools.values()]
        if provider == "openai":
            return [t.to_openai() for t in self._tools.values()]
        if provider == "bedrock":
            return [t.to_bedrock() for t in self._tools.values()]
        raise ValueError(f"unknown provider: {provider}")
