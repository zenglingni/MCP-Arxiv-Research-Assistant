"""跨模块集成测试：Streamlit 请求辅助函数 → FastAPI 应用 → 消息渲染。

通过把 ``streamlit_app.requests.post`` 适配到 ``TestClient``，在不启动真实
网络端口的前提下验证 UI 与后端接口的契约一致性（请求体格式、状态码、
错误提示与 AI 内容提取）。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient

import client_server
import streamlit_app
from tests.fixtures.factories import (
    FakeAgent,
    FakeChatModel,
    FakeMCPClient,
    make_agent_response,
)

pytestmark = pytest.mark.integration


class _TestClientResponseAdapter:
    """将 httpx 响应适配为 requests.Response 的最小接口。"""

    def __init__(self, response) -> None:
        """保存 httpx 响应对象供适配器方法复用。"""
        self._response = response

    def raise_for_status(self) -> None:
        """状态码 >= 400 时抛出带 response 的 HTTPError（与 requests 行为一致）。"""
        if self._response.status_code >= 400:
            error = requests.exceptions.HTTPError(
                f"{self._response.status_code} Error"
            )
            # 挂载响应使 streamlit_app 能读取并展示后端返回的可读 detail。
            error.response = self._response
            raise error

    def json(self):
        """解析 JSON 响应体，非法 JSON 统一转为 ValueError 供 UI 捕获。"""
        try:
            return self._response.json()
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


@pytest.fixture
def wired_client(monkeypatch):
    """将 streamlit_app 的 HTTP 调用路由到 FastAPI TestClient，并注入假 Agent。"""
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "question"},
                {"type": "ai", "content": "researched answer"},
            ]
        )
    )
    monkeypatch.setattr(client_server, "get_model", lambda: FakeChatModel())
    monkeypatch.setattr(client_server, "build_mcp_client", lambda: FakeMCPClient())
    monkeypatch.setattr(
        client_server, "create_react_agent", lambda model, tools, **kwargs: agent
    )
    test_client = TestClient(client_server.app)

    def fake_post(url, headers=None, json=None, timeout=None):
        """模拟 requests.post：忽略主机名，直接按路径调用本地 ASGI 应用。"""
        # 忽略主机名，直接按路径调用本地 ASGI 应用
        response = test_client.post("/research", json=json)
        return _TestClientResponseAdapter(response)

    errors: list[str] = []
    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    monkeypatch.setattr(
        streamlit_app, "st", SimpleNamespace(error=lambda message: errors.append(message))
    )
    return SimpleNamespace(test_client=test_client, agent=agent, errors=errors)


@pytest.mark.positive
@pytest.mark.core_path("client_research")
@pytest.mark.core_path("ui_chat")
def test_streamlit_helper_contract_with_fastapi(wired_client):
    """正向：UI 辅助函数调用后端接口并获得可解析的 AI 回复。"""
    payload = streamlit_app.query_research_assistant("Explain attention")
    assert payload is not None
    assert streamlit_app.extract_ai_response(payload) == "researched answer"
    assert wired_client.errors == []
    assert wired_client.agent.calls[0][0]["messages"] == [
        {"role": "user", "content": "Explain attention"}
    ]


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_streamlit_multiturn_history_contract(wired_client):
    """边界：多轮历史消息以文本形式提交并得到后端响应。"""
    history = streamlit_app.build_message_history(
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]
    )
    payload = streamlit_app.query_research_assistant(history)
    assert payload is not None
    assert streamlit_app.extract_ai_response(payload) == "researched answer"
    sent_prompt = wired_client.agent.calls[0][0]["messages"][0]["content"]
    assert sent_prompt == "User:\nq1\nAssistant:\na1\nUser:\nq2"


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_streamlit_surfaces_backend_error_status(wired_client, monkeypatch):
    """异常：后端返回 502 时 UI 捕获 HTTP 错误并给出可读提示。"""

    class BrokenAgent:
        """模拟执行失败的 Agent 替身，用于验证 502 脱敏错误链路。"""

        async def ainvoke(self, payload, debug=False):
            """固定抛出内部异常，确保响应不泄漏敏感细节。"""
            raise RuntimeError("internal failure detail")

    monkeypatch.setattr(
        client_server, "create_react_agent", lambda model, tools, **kwargs: BrokenAgent()
    )
    payload = streamlit_app.query_research_assistant("trigger failure")
    assert payload is None
    assert wired_client.errors and wired_client.errors[0].startswith(
        "Error connecting to API:"
    )
    assert "Failed to process the research request." in wired_client.errors[0]
    assert "internal failure detail" not in wired_client.errors[0]
    assert wired_client.agent.calls == []


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_streamlit_surfaces_fastapi_validation_detail(wired_client):
    """异常：超长 prompt 触发 FastAPI 422 时 UI 展示可读校验信息。"""
    payload = streamlit_app.query_research_assistant(
        "x" * (client_server.MAX_PROMPT_LENGTH + 1)
    )
    assert payload is None
    assert len(wired_client.errors) == 1
    assert wired_client.errors[0].startswith("Error connecting to API:")
    assert "at most" in wired_client.errors[0]
    assert str(client_server.MAX_PROMPT_LENGTH) in wired_client.errors[0]
    assert "422 Client Error" not in wired_client.errors[0]
    assert wired_client.agent.calls == []
