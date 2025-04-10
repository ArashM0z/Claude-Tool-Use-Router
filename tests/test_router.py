import json

from pydantic import BaseModel

from tools_router import Router, ToolRegistry, ToolSpec
from tools_router.router import ToolCallRequest


class _AddArgs(BaseModel):
    a: int
    b: int


def _add(a: int, b: int) -> int:
    return a + b


class _RaiserArgs(BaseModel):
    msg: str


def _raise(msg: str) -> None:
    raise RuntimeError(msg)


def _build() -> Router:
    reg = ToolRegistry()
    reg.register(ToolSpec("add", "add ints", _AddArgs, _add))
    reg.register(ToolSpec("raise", "raises", _RaiserArgs, _raise))
    return Router(reg)


def test_dispatch_returns_serialised_result():
    r = _build()
    res = r.dispatch(ToolCallRequest(name="add", arguments={"a": 1, "b": 2}))
    assert not res.is_error
    assert json.loads(res.content) == 3


def test_dispatch_returns_error_for_unknown_tool():
    r = _build()
    res = r.dispatch(ToolCallRequest(name="nope", arguments={}))
    assert res.is_error
    assert "unknown tool" in res.content


def test_dispatch_returns_error_on_invalid_arguments():
    r = _build()
    res = r.dispatch(ToolCallRequest(name="add", arguments={"a": 1}))
    assert res.is_error
    assert "invalid_arguments" in res.content


def test_dispatch_returns_error_when_handler_raises():
    r = _build()
    res = r.dispatch(ToolCallRequest(name="raise", arguments={"msg": "boom"}))
    assert res.is_error
    payload = json.loads(res.content)
    assert payload["error"] == "RuntimeError"
    assert payload["message"] == "boom"


def test_dispatch_many_preserves_order():
    r = _build()
    reqs = [
        ToolCallRequest(name="add", arguments={"a": 1, "b": 1}),
        ToolCallRequest(name="add", arguments={"a": 5, "b": 5}),
    ]
    out = r.dispatch_many(reqs)
    assert [json.loads(o.content) for o in out] == [2, 10]
