"""FastAPI 客户端集成测试。

使用 FastAPI ``TestClient`` 走真实路由与 ``process_prompt`` 实现，
仅通过 monkeypatch 替换模型/MCP 客户端/Agent 工厂，验证
``/health`` 与 ``/research`` 的完整请求处理、消息序列化与错误映射。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import client_server
from tests.fixtures.factories import (
    FakeAgent,
    FakeChatModel,
    FakeMCPClient,
    make_agent_response,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def api_client() -> TestClient:
    """返回绑定真实 app 的 TestClient。"""
    return TestClient(client_server.app)


def _patch_success_pipeline(monkeypatch, response_messages, captured=None):
    """注入成功的模型/MCP/Agent 工厂链路，返回 FakeAgent 供断言。

    ``response_messages`` 支持两种形式：JSON 规格字典列表（通过统一工厂
    构造消息对象）或已构造好的消息对象列表。
    """
    if response_messages and not isinstance(response_messages[0], dict):
        agent_response = {"messages": list(response_messages)}
    else:
        agent_response = make_agent_response(response_messages)
    agent = FakeAgent(agent_response)

    def fake_get_model():
        """返回假 DeepSeek 模型，避免集成测试读取真实密钥或访问网络。"""
        return FakeChatModel(model="fake-model")

    def fake_build_mcp_client():
        """返回提供两个示例工具的假 MCP 客户端，并可记录工具调用次数。"""
        tools = ["search_arxiv", "extract_article_content"]
        if captured is not None:
            captured["mcp_client"] = FakeMCPClient(tools=tools)
            return captured["mcp_client"]
        return FakeMCPClient(tools=tools)

    def fake_create_react_agent(model, tools, **kwargs):
        """捕获模型/工具/系统提示词参数并返回预设 FakeAgent。"""
        if captured is not None:
            captured["agent_model"] = model
            captured["agent_tools"] = tools
            captured["state_modifier"] = kwargs.get("state_modifier")
        return agent

    monkeypatch.setattr(client_server, "get_model", fake_get_model)
    monkeypatch.setattr(client_server, "build_mcp_client", fake_build_mcp_client)
    monkeypatch.setattr(client_server, "create_react_agent", fake_create_react_agent)
    return agent


@pytest.mark.positive
@pytest.mark.core_path("client_research")
def test_research_end_to_end_within_app(api_client, monkeypatch, agent_responses):
    """正向：请求经路由 → process_prompt → Agent → 消息序列化完整链路。"""
    captured: dict = {}
    agent = _patch_success_pipeline(
        monkeypatch, agent_responses["research_success"]["messages"], captured
    )

    response = api_client.post("/research", json={"prompt": "Find recent papers"})

    assert response.status_code == 200
    body = response.json()
    assert body["messages"] == [
        {"human": "Find recent papers about RAG"},
        {
            "ai": "Here is a summary of the retrieved papers: Attention Is All You Need."
        },
    ]
    assert isinstance(captured["agent_model"], FakeChatModel)
    assert captured["agent_tools"] == ["search_arxiv", "extract_article_content"]
    assert captured["state_modifier"] == client_server.AGENT_SYSTEM_PROMPT
    assert captured["mcp_client"].get_tools_calls == 1
    assert agent.calls[0][0]["messages"] == [{"role": "user", "content": "Find recent papers"}]


@pytest.mark.boundary
@pytest.mark.core_path("client_research")
def test_research_serializes_multimodal_message_content(api_client, monkeypatch):
    """边界：Agent 返回多模态内容块时仍序列化为可 JSON 化的字符串。"""
    messages = [
        SimpleNamespace(type="human", content="question"),
        SimpleNamespace(
            type="ai",
            content=[{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}],
        ),
        SimpleNamespace(type="ai", content="   "),
    ]
    _patch_success_pipeline(monkeypatch, messages)

    response = api_client.post("/research", json={"prompt": "question"})

    assert response.status_code == 200
    assert response.json() == {
        "messages": [{"human": "question"}, {"ai": "part1part2"}]
    }


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_returns_503_when_model_env_missing(api_client, monkeypatch):
    """异常：未配置 DEEPSEEK_API_KEY 时返回 503 并仅暴露变量名。"""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    response = api_client.post("/research", json={"prompt": "hello"})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "DEEPSEEK_API_KEY" in detail


@pytest.mark.error
@pytest.mark.core_path("client_research")
def test_research_returns_502_when_agent_fails(api_client, monkeypatch):
    """异常：Agent 执行异常时返回脱敏的 502 错误。"""
    agent = FakeAgent(RuntimeError("upstream secret token=abc123"))
    monkeypatch.setattr(client_server, "get_model", lambda: FakeChatModel())
    monkeypatch.setattr(client_server, "build_mcp_client", lambda: FakeMCPClient())
    monkeypatch.setattr(
        client_server, "create_react_agent", lambda model, tools, **kwargs: agent
    )

    response = api_client.post("/research", json={"prompt": "hello"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Failed to process the research request."}
    assert "abc123" not in response.text


@pytest.mark.error
def test_research_returns_422_for_blank_prompt(api_client):
    """异常：空白 prompt 在请求模型层被拒绝，返回 422。"""
    response = api_client.post("/research", json={"prompt": "   "})
    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.positive
def test_health_check_ready_for_orchestration(api_client):
    """正向：容器编排可依赖 /health 探针确认服务存活。"""
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
