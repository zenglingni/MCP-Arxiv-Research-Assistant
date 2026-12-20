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
        """保存预设响应体、JSON 解析异常与状态异常。"""
        self.payload = payload
        self.json_error = json_error
        self.status_error = status_error

    def raise_for_status(self) -> None:
        """在预设了状态异常时抛出，模拟 requests 的非 2xx 行为。"""
        if self.status_error is not None:
            raise self.status_error

    def json(self):
        """返回预设响应体；配置了 json_error 时模拟非法 JSON。"""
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
        """记录请求参数并返回预设成功响应。"""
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
        """记录 URL 与超时并返回成功响应。"""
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
        """模拟连接失败，固定抛出 ConnectionError。"""
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    assert streamlit_app.query_research_assistant("hi") is None
    assert len(errors) == 1
    assert errors[0].startswith("连接研究服务失败：")
    assert "connection refused" in errors[0]


@pytest.mark.error
def test_query_research_assistant_handles_http_error_status(monkeypatch):
    """异常：无响应体的 HTTP 错误回退到底层异常文本并提示错误。"""
    errors = _install_fake_st(monkeypatch)
    http_error = requests.exceptions.HTTPError("500 Server Error")
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse({"detail": "x"}, status_error=http_error),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == ["连接研究服务失败：500 Server Error"]


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_query_research_assistant_surfaces_http_error_string_detail(monkeypatch):
    """异常：HTTP 错误优先展示翻译为中文的后端字符串 detail。"""
    errors = _install_fake_st(monkeypatch)
    error_response = _FakeResponse(
        {"detail": "`prompt` must be at most 32000 characters long."}
    )
    http_error = requests.exceptions.HTTPError(
        "422 Client Error: Unprocessable Entity"
    )
    http_error.response = error_response
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse(status_error=http_error),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == [
        "连接研究服务失败：问题内容过长，请精简后再试（最多 32000 个字符）。"
    ]


@pytest.mark.error
def test_query_research_assistant_surfaces_http_error_validation_detail(monkeypatch):
    """异常：FastAPI 422 的 detail 列表被拼接并展示给用户。"""
    errors = _install_fake_st(monkeypatch)
    error_response = _FakeResponse(
        {
            "detail": [
                {
                    "loc": ["body", "prompt"],
                    "msg": "String should have at most 32000 characters",
                    "type": "string_too_long",
                }
            ]
        }
    )
    http_error = requests.exceptions.HTTPError("422 Unprocessable Entity")
    http_error.response = error_response
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse(status_error=http_error),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == [
        "连接研究服务失败：问题内容过长，请精简后再试（最多 32000 个字符）。"
    ]


@pytest.mark.error
def test_query_research_assistant_http_error_falls_back_on_unreadable_body(
    monkeypatch,
):
    """异常：HTTP 错误响应体非法 JSON 或无 detail 时回退到底层错误文本。"""
    errors = _install_fake_st(monkeypatch)
    invalid_json_error = requests.exceptions.HTTPError("502 Bad Gateway")
    invalid_json_error.response = _FakeResponse(json_error=ValueError("not json"))
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse(status_error=invalid_json_error),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == ["连接研究服务失败：502 Bad Gateway"]

    errors.clear()
    no_detail_error = requests.exceptions.HTTPError("503 Service Unavailable")
    no_detail_error.response = _FakeResponse({"unexpected": True})
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda *a, **k: _FakeResponse(status_error=no_detail_error),
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == ["连接研究服务失败：503 Service Unavailable"]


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
    assert errors and errors[0].startswith("研究服务返回了无法解析的响应：")


@pytest.mark.error
def test_query_research_assistant_rejects_non_object_payload(monkeypatch):
    """异常：JSON 负载不是对象（如列表）时拒绝返回并提示。"""
    errors = _install_fake_st(monkeypatch)
    monkeypatch.setattr(
        streamlit_app.requests, "post", lambda *a, **k: _FakeResponse(["not", "dict"])
    )
    assert streamlit_app.query_research_assistant("hi") is None
    assert errors == ["研究服务返回了无效的响应格式，请稍后重试。"]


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
    assert streamlit_app.build_message_history([], max_chars=10) == ""
    assert streamlit_app.build_message_history(
        [{}, {"content": "hi"}, {"role": "assistant", "content": 42}]
    ) == "User:\n\nUser:\nhi\nAssistant:\n42"


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_build_message_history_keeps_full_history_within_budget():
    """正向：历史总长度未超过 max_chars 时完整保留所有消息。"""
    messages = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    expected = "User:\nq1\nAssistant:\na1\nUser:\nq2"
    assert streamlit_app.build_message_history(messages, max_chars=len(expected)) == expected


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_build_message_history_trims_oldest_messages_to_budget():
    """边界：超出 max_chars 时从最旧消息开始丢弃，保留最近的连续历史。"""
    messages = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "assistant", "content": "recent answer"},
        {"role": "user", "content": "latest"},
    ]
    recent = "Assistant:\nrecent answer\nUser:\nlatest"
    result = streamlit_app.build_message_history(messages, max_chars=len(recent))
    assert result == recent
    assert result.endswith("User:\nlatest")


@pytest.mark.boundary
def test_build_message_history_keeps_latest_message_when_over_budget():
    """边界：最新一条消息本身超过 max_chars 时原样返回，避免发送空 prompt。"""
    latest = "User:\n" + "x" * 100
    messages = [
        {"role": "user", "content": "old"},
        {"role": "user", "content": "x" * 100},
    ]
    assert streamlit_app.build_message_history(messages, max_chars=10) == latest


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
    """正向：字符串 detail 被转换为可读的中文错误提示。"""
    assert (
        streamlit_app.error_detail(agent_responses["research_error_detail"])
        == "研究请求处理失败，请稍后重试。"
    )


@pytest.mark.positive
def test_error_detail_joins_validation_messages(agent_responses):
    """正向：FastAPI 422 的 detail 列表被拼接并转换为中文提示。"""
    assert (
        streamlit_app.error_detail(agent_responses["validation_error_detail"])
        == "问题内容过短，请至少输入 1 个字符。"
    )


@pytest.mark.boundary
def test_error_detail_falls_back_for_unknown_shapes():
    """边界：未知/空/非字符串非列表 detail 使用兜底提示。"""
    fallback = "研究助手返回了未预期的响应，请稍后重试。"
    assert streamlit_app.error_detail(["not", "a", "dict"]) == fallback
    assert streamlit_app.error_detail({}) == fallback
    assert streamlit_app.error_detail({"detail": ""}) == fallback
    assert streamlit_app.error_detail({"detail": 123}) == fallback
    assert streamlit_app.error_detail({"detail": []}) == fallback
    assert streamlit_app.error_detail(
        {"detail": ["raw", {"msg": ""}, {"msg": "second"}]}
    ) == "second"


# ---------------------------------------------------------------------------
# 错误信息中文化与青春活力主题配置
# ---------------------------------------------------------------------------
@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        ("Failed to process the research request.", "研究请求处理失败，请稍后重试。"),
        ("  `prompt` must not be blank.  ", "问题内容不能为空。"),
        ("`prompt` must be a non-empty string.", "问题内容不能为空。"),
        ("Field required", "缺少必填字段。"),
        ("String should have at least 1 characters", "问题内容过短，请至少输入 1 个字符。"),
        (
            "Environment variable 'DEEPSEEK_API_KEY' is required and cannot be empty.",
            "服务配置不完整，请检查环境变量 DEEPSEEK_API_KEY。",
        ),
        (
            "Environment variable 'RESEARCH_TIMEOUT' is not set and has no default value.",
            "服务配置不完整，请检查环境变量 RESEARCH_TIMEOUT。",
        ),
        ("自定义的未知错误", "自定义的未知错误"),
    ],
)
def test_localize_error_detail_maps_known_messages(detail, expected):
    """边界：已知英文错误映射为中文，未知内容去除首尾空白后原样透传。"""
    assert streamlit_app._localize_error_detail(detail) == expected


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_theme_css_defines_youthful_palette_and_interaction_states():
    """正向：主题样式包含青绿/天蓝/珊瑚橙/明黄主色，并统一悬停、焦点与响应式状态。"""
    css = streamlit_app.THEME_CSS
    for color in ("#0d9488", "#0ea5e9", "#ff7a59", "#facc15"):
        assert color in css
    for token in (
        "--app-primary",
        "--app-sky",
        "--app-coral",
        "--app-sun",
        ".stButton > button:hover",
        ".stButton > button:focus-visible",
        '[data-testid="stChatInput"] > div:focus-within',
        '.stTabs [aria-selected="true"]',
        "@media (max-width: 768px)",
        "prefers-reduced-motion",
    ):
        assert token in css
    # 旧版 Streamlit 默认红色不再作为主题色出现
    assert "#ff4b4b" not in css


@pytest.mark.positive
def test_streamlit_theme_config_matches_css_palette(project_root):
    """正向：.streamlit/config.toml 的主题配色与 THEME_CSS 保持一致。"""
    config_text = (project_root / ".streamlit" / "config.toml").read_text(
        encoding="utf-8"
    )
    for expected in (
        "[theme]",
        'primaryColor = "#0d9488"',
        'backgroundColor = "#f5fbff"',
        'secondaryBackgroundColor = "#e6f7f5"',
        'textColor = "#173042"',
        'buttonRadius = "0.75rem"',
        "[theme.sidebar]",
    ):
        assert expected in config_text
    # [client] 区块内允许存在中文配置注释，只需保证 toolbarMode 位于该区块下
    assert "[client]" in config_text
    assert config_text.index("[client]") < config_text.index('toolbarMode = "minimal"')
    assert "#ff4b4b" not in config_text


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_visible_ui_copy_constants_are_simplified_chinese():
    """边界：界面文案常量均为简体中文，仅保留 arXiv/MCP 等专有名词。"""
    for text in (
        streamlit_app.PAGE_TITLE,
        streamlit_app.PAGE_DESCRIPTION,
        streamlit_app.FOOTER_CAPTION,
        streamlit_app.CHAT_INPUT_PLACEHOLDER,
        streamlit_app.SPINNER_TEXT,
        streamlit_app.EMPTY_CHAT_HINT,
        streamlit_app.NEW_CHAT_TITLE,
        streamlit_app.CONNECT_ERROR_PREFIX,
        streamlit_app.INVALID_JSON_PREFIX,
        streamlit_app.INVALID_PAYLOAD_TEXT,
        streamlit_app.DEFAULT_ERROR_DETAIL,
    ):
        assert any("\u4e00" <= char <= "\u9fff" for char in text)
    assert "Research Assistant" not in streamlit_app.PAGE_TITLE
    assert "Error connecting" not in streamlit_app.CONNECT_ERROR_PREFIX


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
