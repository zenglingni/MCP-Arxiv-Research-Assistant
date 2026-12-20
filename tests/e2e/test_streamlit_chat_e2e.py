"""Streamlit 端到端流程测试。

使用 Streamlit 官方 ``AppTest`` 真实执行 ``src/streamlit_app.py`` 脚本，
并通过替换 ``requests.post`` 将请求路由到真实 FastAPI 应用（仅替换
模型/MCP/Agent 工厂），覆盖对话、多轮上下文、新建会话与后端失败提示。
"""

from __future__ import annotations

import requests
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import client_server
import message_actions
from tests.fixtures.factories import (
    FakeAgent,
    FakeChatModel,
    FakeMCPClient,
    make_agent_response,
)

pytestmark = pytest.mark.e2e


class _ResponseAdapter:
    """把 ``httpx`` 响应适配为 ``requests.Response`` 所需的最小接口。"""

    def __init__(self, response) -> None:
        """保存 httpx 响应对象供适配器方法复用。"""
        self._response = response

    def raise_for_status(self) -> None:
        """状态码 >= 400 时抛出带 response 的 HTTPError（模拟 requests 行为）。"""
        if self._response.status_code >= 400:
            error = requests.exceptions.HTTPError(
                f"{self._response.status_code} Error"
            )
            # 将响应挂到异常上，供 streamlit_app 解析后端返回的可读 detail。
            error.response = self._response
            raise error

    def json(self):
        """解析 JSON 响应体，非法 JSON 统一转为 ValueError 供 UI 捕获。"""
        try:
            return self._response.json()
        except ValueError as exc:
            raise ValueError(str(exc)) from exc


def _wire_full_stack(monkeypatch, project_root, *, agent):
    """装配 UI → FastAPI → process_prompt → 假 Agent 的完整链路。"""
    monkeypatch.setattr(client_server, "get_model", lambda: FakeChatModel())
    monkeypatch.setattr(client_server, "build_mcp_client", lambda: FakeMCPClient())
    monkeypatch.setattr(
        client_server, "create_react_agent", lambda model, tools, **kwargs: agent
    )
    test_client = TestClient(client_server.app)
    received: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        """拦截 requests.post，将请求转发给 FastAPI TestClient 并记录参数。"""
        received.append({"url": url, "json": json, "timeout": timeout})
        response = test_client.post("/research", json=json)
        return _ResponseAdapter(response)

    monkeypatch.setattr(requests, "post", fake_post)
    app_path = str(project_root / "src" / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    return at, received


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_chat_turn_end_to_end(monkeypatch, project_root):
    """正向：输入问题后经后端 Agent 得到回复并写入会话历史。"""
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "What is RAG?"},
                {"type": "ai", "content": "E2E answer about RAG."},
            ]
        )
    )
    at, received = _wire_full_stack(monkeypatch, project_root, agent=agent)

    at.chat_input[0].set_value("What is RAG?").run()

    assert not at.exception
    markdown_values = [element.value for element in at.markdown]
    assert "What is RAG?" in markdown_values
    assert "E2E answer about RAG." in markdown_values
    assert len(at.error) == 0
    assert received == [
        {
            "url": "http://localhost:8080/research",
            "json": {"prompt": "What is RAG?"},
            "timeout": 300.0,
        }
    ]
    chats = at.session_state["chats"]
    assert chats[1]["title"] == "新对话"
    assert chats[1]["messages"] == [
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "E2E answer about RAG."},
    ]
    assert agent.calls[0][0]["messages"] == [
        {"role": "user", "content": "What is RAG?"}
    ]


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_multi_turn_conversation_sends_history_end_to_end(monkeypatch, project_root):
    """边界：第二轮对话将历史消息展平为上下文发送给后端。"""
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "question"},
                {"type": "ai", "content": "E2E answer about RAG."},
            ]
        )
    )
    at, received = _wire_full_stack(monkeypatch, project_root, agent=agent)

    at.chat_input[0].set_value("What is RAG?").run()
    at.chat_input[0].set_value("Follow up").run()

    assert not at.exception
    assert len(received) == 2
    second_prompt = received[1]["json"]["prompt"]
    assert second_prompt == (
        "User:\nWhat is RAG?\nAssistant:\nE2E answer about RAG.\nUser:\nFollow up"
    )
    messages = at.session_state["chats"][1]["messages"]
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_long_history_follow_up_no_longer_returns_422(monkeypatch, project_root):
    """回归：首轮 AI 回复较长（历史超过旧 8000 上限）后追问仍能成功。"""
    long_answer = "论文结果：" + "A" * 8500
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "question"},
                {"type": "ai", "content": long_answer},
            ]
        )
    )
    at, received = _wire_full_stack(monkeypatch, project_root, agent=agent)

    at.chat_input[0].set_value("找几篇论文").run()
    at.chat_input[0].set_value("没有链接吗").run()

    assert not at.exception
    assert len(received) == 2
    second_prompt = received[1]["json"]["prompt"]
    assert len(second_prompt) > 8000
    assert "没有链接吗" in second_prompt
    assert len(at.error) == 0
    messages = at.session_state["chats"][1]["messages"]
    assert messages[-2]["content"] == "没有链接吗"


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_assistant_actions_like_favorite_flow_end_to_end(monkeypatch, project_root):
    """正向：真实 Streamlit 运行时下助手回答操作栏可点赞、收藏并在侧边栏查看。"""
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "question"},
                {"type": "ai", "content": "E2E answer about RAG."},
            ]
        )
    )
    at, _ = _wire_full_stack(monkeypatch, project_root, agent=agent)

    at.chat_input[0].set_value("What is RAG?").run()
    assert not at.exception

    key = message_actions.build_message_key(1, 1, "E2E answer about RAG.")
    assert at.button(key=f"like_{key}").label == "点赞"
    assert at.button(key=f"favorite_{key}").label == "收藏"

    at.button(key=f"like_{key}").click().run()
    assert not at.exception
    assert at.button(key=f"like_{key}").label == "已赞"
    assert at.session_state["message_likes"] == {key: True}

    at.button(key=f"favorite_{key}").click().run()
    assert not at.exception
    assert at.button(key=f"favorite_{key}").label == "已收藏"
    favorites = at.session_state["favorite_messages"]
    assert favorites[0]["message_key"] == key
    assert favorites[0]["content"] == "E2E answer about RAG."
    markdown_values = [element.value for element in at.markdown]
    assert "E2E answer about RAG." in markdown_values
    assert "### 收藏夹（1）" in markdown_values

    at.button(key=f"remove_favorite_{key}").click().run()
    assert not at.exception
    assert at.session_state["favorite_messages"] == []
    assert at.button(key=f"favorite_{key}").label == "收藏"


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_new_chat_button_flow_end_to_end(monkeypatch, project_root):
    """边界：点击「新建对话」创建并切换到新会话，旧会话历史保持不变。"""
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "question"},
                {"type": "ai", "content": "E2E answer about RAG."},
            ]
        )
    )
    at, _ = _wire_full_stack(monkeypatch, project_root, agent=agent)

    at.chat_input[0].set_value("First chat question").run()
    at.button(key="new_chat_btn").click().run()

    assert not at.exception
    chats = at.session_state["chats"]
    assert set(chats.keys()) == {1, 2}
    assert at.session_state["active_chat_id"] == 2
    assert at.session_state["next_chat_id"] == 3
    assert chats[2]["title"].startswith("对话 2（")
    assert len(chats[1]["messages"]) == 2
    assert chats[2]["messages"] == []


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_backend_failure_shows_error_without_leaking_details(
    monkeypatch, project_root
):
    """异常：Agent 内部失败时界面展示脱敏错误提示，仅保留用户消息。"""

    class BrokenAgent:
        """模拟执行时抛出内部异常（含敏感堆栈信息）的 Agent 替身。"""

        async def ainvoke(self, payload, debug=False):
            """固定抛出异常，用于验证后端 502 脱敏与前端错误展示。"""
            raise RuntimeError("internal-secret-stack-detail")

    at, _ = _wire_full_stack(monkeypatch, project_root, agent=BrokenAgent())

    at.chat_input[0].set_value("Trigger failure").run()

    assert not at.exception
    error_messages = [element.value for element in at.error]
    assert error_messages
    assert error_messages[0].startswith("连接研究服务失败：")
    assert "internal-secret-stack-detail" not in error_messages[0]
    assert at.session_state["chats"][1]["messages"] == [
        {"role": "user", "content": "Trigger failure"}
    ]
