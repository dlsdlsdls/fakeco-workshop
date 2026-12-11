"""The spans of an agent run (fakeco/agents/loop.py and fakeco/model.py), as the OpenTelemetry GenAI semantic conventions name them.
No database, no network, no waits."""
import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from fakeco import config, faults, telemetry
from fakeco.agents import loop, policies
from fakeco.agents.loop import Agent, ToolResult

BASE = {"gen_ai.conversation.id": "conv-1", "gen_ai.provider.name": config.PROVIDER, "app.customer.id": "CUS-0001", "app.customer.name": "Customer 1"}
TOOLS = [{"name": "lookup", "description": "Look something up.", "input_schema": {"type": "object", "properties": {}, "required": []}}]


def decide(system, messages, tools):
    """Two tool calls, then an answer once their results are back."""
    if isinstance(messages[-1]["content"], str):
        return [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}, {"type": "tool_use", "id": "toolu_2", "name": "broken", "input": {}}]
    return [{"type": "text", "text": "Here is what I found."}]


async def execute(name, args):
    if name == "broken":
        raise RuntimeError("the backend is down")
    return ToolResult('{"found": true}')


@pytest.fixture
def spans(monkeypatch):
    out, tp = InMemorySpanExporter(), TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(out))
    monkeypatch.setattr(telemetry, "tracer", lambda: tp.get_tracer("test"))
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")
    monkeypatch.delenv("FAKECO_AGENT_MODELS", raising=False)

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)
    monkeypatch.setitem(policies.POLICY, "TestAgent", decide)
    return out


def run():
    return asyncio.run(loop.run(Agent("TestAgent", "You look things up.", TOOLS, execute), [{"role": "user", "content": "Find it."}], BASE))


def test_a_run_is_an_agent_span_with_a_span_per_model_call_and_per_tool_call(spans):
    res = run()
    out, model_name = spans.get_finished_spans(), config.model_for("TestAgent")
    [agent] = [s for s in out if s.name == "invoke_agent TestAgent"]
    chats = [s for s in out if s.name == f"chat {model_name}"]
    tools = {s.name: s for s in out if s.name.startswith("execute_tool ")}
    assert len(chats) == 2 and set(tools) == {"execute_tool lookup", "execute_tool broken"}
    assert res.span_context.span_id == agent.context.span_id   # the evaluation records go on the agent span
    for s in [*chats, *tools.values()]:
        assert s.parent.span_id == agent.context.span_id
    for s in [agent, *chats, *tools.values()]:
        assert s.attributes["gen_ai.agent.name"] == "TestAgent"
        assert s.attributes["gen_ai.conversation.id"] == "conv-1" and s.attributes["app.customer.id"] == "CUS-0001"
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent" and agent.attributes["app.agent.outcome"] == "error"
    assert "error.type" not in agent.attributes and "gen_ai.usage.input_tokens" not in agent.attributes   # a tool failed, but the agent answered
    for c in chats:
        a = c.attributes
        assert a["gen_ai.operation.name"] == "chat" and a["gen_ai.provider.name"] == "anthropic"
        assert a["gen_ai.request.model"] == a["gen_ai.response.model"] == model_name
        assert a["gen_ai.usage.input_tokens"] > 0 and a["gen_ai.usage.output_tokens"] > 0
    assert [tuple(c.attributes["gen_ai.response.finish_reasons"]) for c in chats] == [("tool_use",), ("end_turn",)]
    posts = [s for s in out if s.name == "POST"]
    assert posts and {s.parent.span_id for s in posts} <= {c.context.span_id for c in chats}   # the HTTP request sits under its model call
    ok, broken = tools["execute_tool lookup"], tools["execute_tool broken"]
    assert ok.attributes["gen_ai.operation.name"] == "execute_tool" and ok.attributes["gen_ai.tool.call.id"] == "toolu_1"
    assert ok.attributes["gen_ai.tool.description"] == "Look something up."
    assert "error.type" not in ok.attributes and ok.status.status_code != StatusCode.ERROR
    assert broken.attributes["error.type"] == "RuntimeError" and broken.status.status_code == StatusCode.ERROR


def test_a_rejected_model_call_fails_its_span_and_the_agent_span(spans, monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_LIMIT_TOKENS", 10)
    res = run()
    out = spans.get_finished_spans()
    [agent] = [s for s in out if s.name.startswith("invoke_agent ")]
    [chat] = [s for s in out if s.name.startswith("chat ")]
    assert res.outcome == "context_overflow" and agent.attributes["app.agent.outcome"] == "context_overflow"
    for s in (agent, chat):
        assert s.attributes["error.type"] == "ContextWindowExceededError" and s.status.status_code == StatusCode.ERROR
    assert "gen_ai.usage.input_tokens" not in chat.attributes
    assert not [s for s in out if s.name.startswith("execute_tool ")]
