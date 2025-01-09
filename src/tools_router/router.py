"""Router: dispatches a tool call to the right registered handler."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from tools_router.registry import ToolRegistry

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCallRequest:
    name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass(frozen=True)
class ToolCallResult:
    name: str
    call_id: str | None
    is_error: bool
    content: str  # JSON-encoded


class Router:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def dispatch(self, request: ToolCallRequest) -> ToolCallResult:
        try:
            tool = self.registry.get(request.name)
        except KeyError as e:
            return ToolCallResult(
                name=request.name, call_id=request.call_id,
                is_error=True, content=json.dumps({"error": str(e)}),
            )

        try:
            result = tool.invoke(request.arguments)
        except ValidationError as e:
            log.warning("validation failed for %s: %s", request.name, e)
            return ToolCallResult(
                name=request.name, call_id=request.call_id,
                is_error=True,
                content=json.dumps({"error": "invalid_arguments",
                                    "details": e.errors()}),
            )
        except Exception as e:  # noqa: BLE001
            log.exception("handler raised for %s", request.name)
            return ToolCallResult(
                name=request.name, call_id=request.call_id,
                is_error=True,
                content=json.dumps({"error": type(e).__name__, "message": str(e)}),
            )

        return ToolCallResult(
            name=request.name, call_id=request.call_id,
            is_error=False,
            content=json.dumps(result, default=str),
        )

    def dispatch_many(self, requests: list[ToolCallRequest]
                      ) -> list[ToolCallResult]:
        return [self.dispatch(r) for r in requests]
