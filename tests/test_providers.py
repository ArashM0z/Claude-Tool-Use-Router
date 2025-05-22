from dataclasses import dataclass

from tools_router.providers import (
    format_anthropic_tool_results,
    format_bedrock_tool_results,
    format_openai_tool_results,
    parse_anthropic_tool_calls,
    parse_bedrock_tool_calls,
    parse_openai_tool_calls,
)
from tools_router.router import ToolCallResult


@dataclass
class _Block:
    type: str
    name: str = ""
    input: dict = None
    id: str = ""


@dataclass
class _Message:
    content: list


def test_parse_anthropic_tool_calls():
    msg = _Message(content=[
        _Block(type="text"),
        _Block(type="tool_use", name="add", input={"a": 1, "b": 2}, id="abc"),
    ])
    calls = parse_anthropic_tool_calls(msg)
    assert len(calls) == 1
    assert calls[0].name == "add" and calls[0].call_id == "abc"


def test_format_anthropic_tool_results_block_shape():
    blocks = format_anthropic_tool_results([
        ToolCallResult(name="add", call_id="abc", is_error=False, content="3"),
    ])
    assert blocks[0]["type"] == "tool_result"
    assert blocks[0]["tool_use_id"] == "abc"
    assert blocks[0]["is_error"] is False


@dataclass
class _Func:
    name: str
    arguments: str


@dataclass
class _TC:
    id: str
    function: _Func


@dataclass
class _Msg:
    tool_calls: list


@dataclass
class _Choice:
    message: _Msg


def test_parse_openai_tool_calls_json_decodes_arguments():
    choice = _Choice(message=_Msg(tool_calls=[
        _TC(id="t1", function=_Func(name="add", arguments='{"a": 5, "b": 6}')),
    ]))
    calls = parse_openai_tool_calls(choice)
    assert calls[0].arguments == {"a": 5, "b": 6}


def test_format_openai_tool_results_uses_role_tool():
    out = format_openai_tool_results([
        ToolCallResult(name="add", call_id="t1", is_error=False, content="11"),
    ])
    assert out[0]["role"] == "tool"


def test_parse_bedrock_tool_calls_pulls_toolUse_blocks():
    resp = {"output": {"message": {"content": [
        {"text": "thinking"},
        {"toolUse": {"name": "add", "input": {"a": 7, "b": 8}, "toolUseId": "bt"}},
    ]}}}
    calls = parse_bedrock_tool_calls(resp)
    assert calls[0].name == "add" and calls[0].call_id == "bt"


def test_format_bedrock_tool_results_marks_error_status():
    out = format_bedrock_tool_results([
        ToolCallResult(name="x", call_id="bt", is_error=True, content="oops"),
    ])
    assert out[0]["toolResult"]["status"] == "error"
