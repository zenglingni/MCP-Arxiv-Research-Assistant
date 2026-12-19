"""streamlit_app 纯函数辅助逻辑单元测试。

覆盖 ``query_research_assistant`` 的请求发送/异常兜底、
``build_message_history``、``extract_ai_response``、``error_detail``
以及模块级 API 配置读取。通过替换 ``streamlit_app.st`` 捕获界面提示，
无需启动真实 Streamlit 运行时。
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import requests

import streamlit_app
from app_config import ConfigurationError

pytestmark = pytest.mark.unit


class _FakeResponse:
    """最小化 requests.Response 替身：支持 status 检查与 JSON 解析。"""

    def __init__(self, payload=None, *, json_error: Exception | None = None, status_error=None):
        self.payload = payload
        self.json_error = json_error
        self.status_error = status_error

    def raise_for_status(self) -> None:
        if self.status_error is not None:
            raise self.status_error

    def json(self):
        if self.json_error is not None:
            raise self.json_error
        return self.payload


def _install_fake_st(monkeypatch) -> list[str]:
    """替换 streamlit 模块并返回采集到的错误提示列表。"""
    errors: list[str] = []
    fake_st = SimpleNamespace(error=lambda message: errors.append(message))
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    return errors


# ---------------------------------------------------------------------------
# query_research_assistant
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_query_research_assistant_posts_prompt_and_returns_payload(monkeypatch):
    """正向：以 JSON 方式提交 prompt、携带超时并返回解析后的字典。"""
    errors = _install_fake_st(monkeypatch)
    captured: dict = {}
    expected_payload = {"messages": [{"ai": "answer"}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return _FakeResponse(expected_payload)

    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    monkeypatch.setattr(streamlit_app, "API_URL", "http://api:8080/research")
    monkeypatch.setattr(streamlit_app, "REQUEST_TIMEOUT", 300.0)

    result = streamlit_app.query_research_assistant("find RAG")

    assert result == expected_payload
    assert captured == {
        "url": "http://api:8080/research",
        "headers": {"accept": "application/json"},
        "json": {"prompt": "find RAG"},
        "timeout": 300.0,
    }
    assert errors == []


@pytest.mark.boundary
def test_query_research_assistant_uses_explicit_overrides(monkeypatch):
    """边界：显式传入 api_url/timeout 时覆盖模块默认配置。"""
    errors = _install_fake_st(monkeypatch)
    captured: dict = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, timeout=timeout)
        return _FakeResponse({"ok": True})

    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    result = streamlit_app.query_research_assistant(
        "hi", api_url="http://custom/research", timeout=1.5
    )
    assert result == {"ok": True}
    assert captured == {"url": "http://custom/research", "timeout": 1.5}
    assert errors == []


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_query_research_assistant_handles_connection_error(monkeypatch):
    """异常：网络异常被捕获并展示错误提示，返回 None。"""
    errors = _install_fake_st(monkeypatch)

    def fake_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    assert streamlit_app.query_research_assistant("hi") is None
    assert len(errors) == 1
    assert errors[0].startswith("Error connecting to API:")
    assert "connection refused" in errors[0]


@pytest.mark.error
def test_query_research_assistant_handles_http_error_status(monkeypatch):
    """异常：非 2xx HTTP 状态码触发 raise_for_status 并提示错误。"""
    errors = _install_fake_st(monkeypatch)
    http_error = requests.exceptions.HTTPError("500 Server Error")
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse({"detail": "x"}, status_error=http_error),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors and errors[0].startswith("Error connecting to API:")


@pytest.mark.error
def test_query_research_assistant_handles_invalid_json(monkeypatch):
    """异常：响应体不是合法 JSON 时展示错误并返回 None。"""
    errors = _install_fake_st(monkeypatch)
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse(json_error=ValueError("Expecting value")),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors and errors[0].startswith("Invalid response from API:")


@pytest.mark.error
def test_query_research_assistant_rejects_non_object_payload(monkeypatch):
    """异常：JSON 负载不是对象（如列表）时拒绝返回并提示。"""
    errors = _install_fake_st(monkeypatch)
    monkeypatch.setattr(
        streamlit_app.requests, "post", lambda *a, **k: _FakeResponse(["not", "dict"])
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == ["Invalid response from API: expected a JSON object."]


# ---------------------------------------------------------------------------
# build_message_history
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_build_message_history_formats_roles():
    """正向：将多轮消息按 ``Role:\\ncontent`` 格式拼接。"""
    messages = [
        {"role": "user", "content": "question 1"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "question 2"},
    ]
    assert streamlit_app.build_message_history(messages) == (
        "User:\nquestion 1\nAssistant:\nanswer 1\nUser:\nquestion 2"
    )


@pytest.mark.boundary
def test_build_message_history_handles_empty_and_partial_messages():
    """边界：空列表返回空串；缺失 role/content 使用默认值并强制转字符串。"""
    assert streamlit_app.build_message_history([]) == ""
    assert streamlit_app.build_message_history(
        [{}, {"content": "hi"}, {"role": "assistant", "content": 42}]
    ) == "User:\n\nUser:\nhi\nAssistant:\n42"


# ---------------------------------------------------------------------------
# extract_ai_response
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_extract_ai_response_joins_ai_messages(agent_responses):
    """正向：仅提取 ai 消息并以双换行拼接。"""
    payload = {
        "messages": [
            {"human": "question"},
            {"ai": "first answer"},
            {"tool": "tool output"},
            {"ai": "second answer"},
        ]
    }
    assert streamlit_app.extract_ai_response(payload) == "first answer\n\nsecond answer"
    # 样例数据转换为 API 契约格式后，空的 tool 消息与 human 消息应被忽略
    formatted_messages = [
        {message["type"]: message["content"]}
        for message in agent_responses["research_success"]["messages"]
        if message["type"] == "ai"
    ]
    assert streamlit_app.extract_ai_response({"messages": formatted_messages}).startswith(
        "Here is a summary"
    )


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_extract_ai_response_returns_empty_for_invalid_payloads():
    """边界：空负载/非列表 messages/异常消息项/非字符串内容均返回空串。"""
    assert streamlit_app.extract_ai_response(None) == ""
    assert streamlit_app.extract_ai_response({}) == ""
    assert streamlit_app.extract_ai_response({"messages": "oops"}) == ""
    assert streamlit_app.extract_ai_response({"messages": ["raw", {"ai": 123}, {"ai": ""}]}) == ""


# ---------------------------------------------------------------------------
# error_detail
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_error_detail_reads_string_detail(agent_responses):
    """正向：字符串 detail 直接作为可读错误提示。"""
    assert (
        streamlit_app.error_detail(agent_responses["research_error_detail"])
        == "Failed to process the research request."
    )


@pytest.mark.positive
def test_error_detail_joins_validation_messages(agent_responses):
    """正向：FastAPI 422 的 detail 列表被拼接为一条可读提示。"""
    assert (
        streamlit_app.error_detail(agent_responses["validation_error_detail"])
        == "String should have at least 1 character"
    )


@pytest.mark.boundary
def test_error_detail_falls_back_for_unknown_shapes():
    """边界：未知/空/非字符串非列表 detail 使用兜底提示。"""
    fallback = "The research assistant returned an unexpected response."
    assert streamlit_app.error_detail({}) == fallback
    assert streamlit_app.error_detail({"detail": ""}) == fallback
    assert streamlit_app.error_detail({"detail": 123}) == fallback
    assert streamlit_app.error_detail({"detail": []}) == fallback
    assert streamlit_app.error_detail(
        {"detail": ["raw", {"msg": ""}, {"msg": "second"}]}
    ) == "second"


# ---------------------------------------------------------------------------
# 模块级 API 配置
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_default_api_configuration():
    """正向：默认 API 地址与超时符合文档约定。"""
    assert streamlit_app.API_URL == "http://localhost:8080/research"
    assert streamlit_app.REQUEST_TIMEOUT == 300.0


@pytest.mark.boundary
def test_api_configuration_can_be_overridden_by_env(monkeypatch):
    """边界：环境变量可覆盖 API 地址与请求超时。"""
    monkeypatch.setenv("RESEARCH_API_URL", "http://client-server:8080/research")
    monkeypatch.setenv("RESEARCH_API_TIMEOUT", "12.5")
    try:
        reloaded = importlib.reload(streamlit_app)
        assert reloaded.API_URL == "http://client-server:8080/research"
        assert reloaded.REQUEST_TIMEOUT == 12.5
    finally:
        monkeypatch.delenv("RESEARCH_API_URL", raising=False)
        monkeypatch.delenv("RESEARCH_API_TIMEOUT", raising=False)
        importlib.reload(streamlit_app)


@pytest.mark.error
def test_invalid_timeout_env_fails_fast(monkeypatch):
    """异常：非法超时配置在模块加载阶段快速失败。"""
    monkeypatch.setenv("RESEARCH_API_TIMEOUT", "0")
    try:
        with pytest.raises(ConfigurationError):
            importlib.reload(streamlit_app)
    finally:
        monkeypatch.delenv("RESEARCH_API_TIMEOUT", raising=False)
        importlib.reload(streamlit_app)
