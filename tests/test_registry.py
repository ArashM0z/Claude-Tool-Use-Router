import pytest
from pydantic import BaseModel

from tools_router import ToolRegistry, ToolSpec


class _AddArgs(BaseModel):
    a: int
    b: int


def _add(a: int, b: int) -> int:
    return a + b


def _tool() -> ToolSpec:
    return ToolSpec(name="add", description="Add two integers",
                    input_model=_AddArgs, handler=_add)


def test_registry_rejects_duplicates():
    reg = ToolRegistry()
    reg.register(_tool())
    with pytest.raises(ValueError):
        reg.register(_tool())


def test_registry_get_unknown_raises():
    reg = ToolRegistry()
    with pytest.raises(KeyError):
        reg.get("nope")


def test_export_anthropic_shape():
    reg = ToolRegistry()
    reg.register(_tool())
    out = reg.export("anthropic")
    assert out[0]["name"] == "add"
    assert "input_schema" in out[0]


def test_export_openai_uses_function_wrapper():
    reg = ToolRegistry()
    reg.register(_tool())
    out = reg.export("openai")
    assert out[0]["type"] == "function"
    assert out[0]["function"]["name"] == "add"


def test_export_bedrock_uses_toolSpec_wrapper():
    reg = ToolRegistry()
    reg.register(_tool())
    out = reg.export("bedrock")
    assert "toolSpec" in out[0]
    assert out[0]["toolSpec"]["name"] == "add"


def test_invoke_returns_handler_output():
    t = _tool()
    assert t.invoke({"a": 3, "b": 4}) == 7
