# Tools Router — Provider-Agnostic Tool Use

Define a tool once with a Pydantic schema; dispatch it to **Anthropic
Claude**, **OpenAI Chat**, or **AWS Bedrock** without rewriting any
calling code. Includes:

- A `ToolRegistry` with strict schema validation.
- A `Router` that turns a structured `ToolCallRequest` into a `ToolCallResult`,
  catching argument-validation errors and handler exceptions and
  serialising them as the provider expects.
- Provider shims (`parse_*_tool_calls`, `format_*_tool_results`) for the
  three major SDKs — imported lazily so the core package has zero LLM
  vendor dependencies.

## Quickstart

```python
from pydantic import BaseModel
from tools_router import Router, ToolRegistry, ToolSpec

class WeatherArgs(BaseModel):
    city: str

def get_weather(city: str) -> dict:
    return {"city": city, "temp_c": 12}

registry = ToolRegistry()
registry.register(ToolSpec(
    name="get_weather",
    description="Current weather for a city",
    input_model=WeatherArgs,
    handler=get_weather,
))
router = Router(registry)

# Export to Anthropic format
tools = registry.export("anthropic")
# After Claude responds with a tool_use block:
# from tools_router.providers import parse_anthropic_tool_calls
# requests = parse_anthropic_tool_calls(claude_message)
# results = router.dispatch_many(requests)
```

## Why this design

Three things kept biting me when wiring tool use into agent loops:

1. **Schema drift** — JSON schema drifts from the handler signature.
   Pydantic input models give you a single source of truth.
2. **Provider variance** — Anthropic uses `tool_use` blocks, OpenAI uses
   `tool_calls`, Bedrock uses `toolUse`. The Router formats results in
   whichever shape you need without leaking provider knowledge into your
   tool handlers.
3. **Error swallowing** — A handler that raises shouldn't crash the
   agent loop; it should produce an `is_error=True` `tool_result` so the
   model can recover. The Router handles validation errors and
   exceptions uniformly.

## Layout

```
src/tools_router/
├── registry.py    # ToolSpec + ToolRegistry + per-provider export()
├── router.py      # Router + ToolCallRequest + ToolCallResult
├── providers.py   # parse_/format_ shims for Anthropic / OpenAI / Bedrock
└── cli.py         # tools-router --registry mod:obj --provider …
tests/             # registry, router, all three provider shims
```
