"""message_actions 回答操作模块单元测试。

覆盖复制按钮 HTML/JS 生成、点赞与收藏状态读写、分享文案/链接编解码、
收藏夹侧边栏与分享链接只读展示，并通过 FakeStreamlit 驱动界面分支，
确保正常、边界与异常场景均有稳定验证。
"""

from __future__ import annotations

import base64

import pytest

import message_actions
from tests.fixtures.fake_streamlit import FakeStreamlit, RerunTriggered

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_st(monkeypatch):
    """注入 FakeStreamlit 并清空可能影响默认分享地址的环境变量。"""
    monkeypatch.delenv(message_actions.SHARE_BASE_URL_ENV, raising=False)
    fake = FakeStreamlit()
    monkeypatch.setattr(message_actions, "st", fake)
    return fake


def _token(text: str) -> str:
    """测试辅助：将文本编码为分享令牌。"""
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


# ---------------------------------------------------------------------------
# 消息键与点赞状态
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_build_message_key_is_stable_and_safe():
    """正向：消息键稳定、仅含安全字符，且随会话/下标/内容变化。"""
    first = message_actions.build_message_key(1, 2, "回答内容")
    assert first == message_actions.build_message_key(1, 2, "回答内容")
    assert first.startswith("1-2-")
    assert all(char.isalnum() or char == "-" for char in first)
    assert first != message_actions.build_message_key(2, 2, "回答内容")
    assert first != message_actions.build_message_key(1, 3, "回答内容")
    assert first != message_actions.build_message_key(1, 2, "另一条回答")


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_toggle_like_and_cancel_like():
    """正向：点赞与取消点赞状态正确切换并记录在会话状态。"""
    state: dict = {}
    key = "1-1-abc"
    assert message_actions.is_liked(state, key) is False

    assert message_actions.toggle_like(state, key) is True
    assert message_actions.is_liked(state, key) is True
    assert state[message_actions.LIKES_STATE_KEY] == {key: True}

    assert message_actions.toggle_like(state, key) is False
    assert message_actions.is_liked(state, key) is False
    assert state[message_actions.LIKES_STATE_KEY] == {}


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_like_helpers_tolerate_corrupted_state():
    """边界：点赞状态缺失或被写成非字典类型时安全回退并自动修复。"""
    state = {message_actions.LIKES_STATE_KEY: ["corrupted"]}
    assert message_actions.is_liked(state, "k") is False
    assert message_actions.toggle_like(state, "k") is True
    assert state[message_actions.LIKES_STATE_KEY] == {"k": True}


# ---------------------------------------------------------------------------
# 收藏状态读写
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_toggle_favorite_adds_and_removes_snapshot():
    """正向：收藏保存内容快照与来源信息，再次点击可取消收藏。"""
    state: dict = {}
    assert message_actions.toggle_favorite(
        state,
        message_key="1-1-abc",
        chat_id=1,
        chat_title="Chat A",
        content="完整回答内容",
        saved_at="2026-12-20 10:00",
    ) is True
    assert message_actions.is_favorited(state, "1-1-abc") is True
    favorites = message_actions.get_favorites(state)
    assert favorites == [
        {
            "message_key": "1-1-abc",
            "chat_id": 1,
            "chat_title": "Chat A",
            "content": "完整回答内容",
            "saved_at": "2026-12-20 10:00",
        }
    ]

    # 再次切换应移除该收藏并返回 False
    assert message_actions.toggle_favorite(
        state,
        message_key="1-1-abc",
        chat_id=1,
        chat_title="Chat A",
        content="完整回答内容",
    ) is False
    assert message_actions.is_favorited(state, "1-1-abc") is False
    assert message_actions.get_favorites(state) == []


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_favorite_defaults_and_remove_behavior():
    """边界：默认保存时间、空标题回退，以及移除不存在收藏返回 False。"""
    state: dict = {}
    assert message_actions.toggle_favorite(
        state,
        message_key="k0",
        chat_id=2,
        chat_title="Chat B",
        content="older answer",
        saved_at="2026-12-20 09:00",
    ) is True
    assert message_actions.toggle_favorite(
        state,
        message_key="k1",
        chat_id=3,
        chat_title="",
        content="answer",
    ) is True
    favorites = message_actions.get_favorites(state)
    assert [item["message_key"] for item in favorites] == ["k0", "k1"]
    item = favorites[1]
    assert item["chat_title"] == "对话"
    # 未传入 saved_at 时自动生成 "YYYY-MM-DD HH:MM" 格式（共 16 个字符）
    assert len(item["saved_at"]) == 16

    assert message_actions.remove_favorite(state, "missing") is False
    assert message_actions.remove_favorite(state, "k1") is True
    assert message_actions.remove_favorite(state, "k0") is True
    assert state[message_actions.FAVORITES_STATE_KEY] == []


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("not-a-list", []),
        (
            [123, {"message_key": 5}, {"message_key": "valid", "content": "ok"}],
            [{"message_key": "valid", "content": "ok"}],
        ),
    ],
)
def test_get_favorites_filters_corrupted_entries(stored, expected):
    """边界：收藏状态非列表或混入非法条目时仅返回合法条目。"""
    state = {message_actions.FAVORITES_STATE_KEY: stored}
    assert message_actions.get_favorites(state) == expected


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize(
    ("message_key", "content"),
    [
        ("", "answer"),
        (None, "answer"),
        ("key", ""),
        ("key", "   "),
        ("key", None),
    ],
)
def test_toggle_favorite_rejects_invalid_input(message_key, content):
    """异常：非法消息键或空回答内容拒绝收藏并抛出可读 ValueError。"""
    with pytest.raises(ValueError):
        message_actions.toggle_favorite(
            {},
            message_key=message_key,
            chat_id=1,
            chat_title="Chat",
            content=content,
        )


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_toggle_favorite_overwrites_corrupted_storage():
    """异常：收藏存储被破坏为非列表时仍能正常加入新收藏。"""
    state = {message_actions.FAVORITES_STATE_KEY: "broken"}
    assert message_actions.toggle_favorite(
        state,
        message_key="k1",
        chat_id=1,
        chat_title="Chat",
        content="answer",
        saved_at="2026-12-20 10:00",
    ) is True
    assert [item["message_key"] for item in state[message_actions.FAVORITES_STATE_KEY]] == [
        "k1"
    ]


# ---------------------------------------------------------------------------
# 分享文案与链接
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_share_text_and_link_roundtrip():
    """正向：分享文案带标题；链接编解码可无损还原中文与特殊字符。"""
    content = "研究回答：包含中文、emoji 🚀 与符号 </script> & ?#"
    share_text = message_actions.build_share_text(content)
    assert share_text.startswith(message_actions.SHARE_TEXT_HEADER)
    assert share_text.endswith(content)
    # 分享文案标题统一为简体中文，仅保留 arXiv 专有名词
    assert "研究回答" in message_actions.SHARE_TEXT_HEADER
    assert "Research Assistant" not in message_actions.SHARE_TEXT_HEADER

    link = message_actions.build_share_link(content, base_url="https://example.com/")
    assert link.startswith("https://example.com/?share=")
    token = link.split("?share=", 1)[1]
    assert message_actions.decode_share_content(token) == content
    # 未去填充的旧令牌也应兼容
    assert message_actions.decode_share_content(_token(content) + "=") == content


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_share_link_respects_env_and_empty_base_fallback(monkeypatch):
    """边界：分享基础地址支持环境变量覆盖，空白基础地址回退默认值。"""
    monkeypatch.setenv(
        message_actions.SHARE_BASE_URL_ENV, "https://share.example.com/base/"
    )
    env_link = message_actions.build_share_link("answer")
    assert env_link.startswith("https://share.example.com/base/?share=")

    fallback_link = message_actions.build_share_link("answer", base_url="   ")
    assert fallback_link.startswith(message_actions.DEFAULT_SHARE_BASE_URL)


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize(
    ("content", "expected_message"),
    [
        ("", "分享文案"),
        ("   ", "分享文案"),
        (None, "分享文案"),
    ],
)
def test_build_share_text_rejects_empty_content(content, expected_message):
    """异常：空回答或非字符串内容无法生成分享文案。"""
    with pytest.raises(message_actions.ShareLinkError) as exc_info:
        message_actions.build_share_text(content)
    assert expected_message in str(exc_info.value)


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize("content", ["", "  ", None])
def test_encode_share_content_rejects_empty_content(content):
    """异常：空内容或不合法类型无法编码为分享令牌。"""
    with pytest.raises(message_actions.ShareLinkError):
        message_actions.encode_share_content(content)


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize(
    ("token", "expected_message"),
    [
        ("", "缺少有效内容"),
        ("   ", "缺少有效内容"),
        (None, "缺少有效内容"),
        ("not@@valid", "无效或已损坏"),
        (_token("   "), "缺少有效内容"),
        (base64.urlsafe_b64encode(b"\xff\xfe").decode("ascii").rstrip("="), "无效或已损坏"),
        ("A" * (message_actions.MAX_SHARE_TOKEN_LENGTH + 1), "过长"),
    ],
)
def test_decode_share_content_rejects_invalid_tokens(token, expected_message):
    """异常/边界：空令牌、非法字符、坏 UTF-8、空内容与超长令牌均报错。"""
    with pytest.raises(message_actions.ShareLinkError) as exc_info:
        message_actions.decode_share_content(token)
    assert expected_message in str(exc_info.value)


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
@pytest.mark.parametrize(
    ("base_url", "expected_message"),
    [
        ("ftp://example.com", "基础地址配置无效"),
        ("http://", "基础地址配置无效"),
        ("https://example.com?x=1", "不能包含查询参数或锚点"),
        ("https://example.com#frag", "不能包含查询参数或锚点"),
    ],
)
def test_build_share_link_rejects_invalid_base_url(base_url, expected_message):
    """异常：非法协议、缺失主机、带查询参数或锚点的基础地址被拒绝。"""
    with pytest.raises(message_actions.ShareLinkError) as exc_info:
        message_actions.build_share_link("answer", base_url=base_url)
    assert expected_message in str(exc_info.value)


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_build_share_link_rejects_oversized_link():
    """边界：回答过长导致链接超过上限时抛出可读异常，提示改用分享文案。"""
    with pytest.raises(message_actions.ShareLinkError) as exc_info:
        message_actions.build_share_link("长回答" * 200, max_length=50)
    assert "改用分享文案" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 复制按钮 HTML/JS
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_build_copy_button_html_contains_clipboard_logic_and_feedback():
    """正向：复制按钮片段包含剪贴板 API、回退方案与成功/失败反馈文案。"""
    html = message_actions.build_copy_button_html("1-1-abc", "完整答案文本")
    assert 'aria-label="复制当前回答"' in html
    assert message_actions.COPY_BUTTON_LABEL in html
    assert "navigator.clipboard" in html
    assert 'document.execCommand("copy")' in html
    assert message_actions.COPY_SUCCESS_TEXT in html
    assert message_actions.COPY_FAILURE_TEXT in html
    assert "完整答案文本" in html
    assert "ma-copy-btn-" in html
    # 复制按钮样式与全局青春活力主题统一，不再使用旧版默认红色
    assert "var(--app-primary" in html
    assert "border-radius: 999px" in html
    assert ":focus-visible" in html
    assert "#ff4b4b" not in html


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_build_copy_button_html_escapes_dangerous_content_and_placeholders():
    """边界：脚本闭合标签、HTML 字符与占位符文本均被安全转义或原样保留。"""
    malicious = '</script><script>alert("x")</script> & %%STATUS_ID%%'
    html = message_actions.build_copy_button_html("1-1-abc", malicious)
    # 用户内容中的 </script> 必须被转义，不能提前闭合脚本标签
    assert '</script><script>alert("x")' not in html
    assert "\\u003c/script\\u003e" in html
    assert "\\u003cscript\\u003ealert" in html
    assert "\\u0026" in html
    # 内容中的占位符文本不应被模板替换逻辑二次处理
    assert "%%STATUS_ID%%" in html

    other_html = message_actions.build_copy_button_html("1-1-abc", "another")
    assert html != other_html
    assert message_actions.build_copy_button_html("1-1-abc", malicious) == html


# ---------------------------------------------------------------------------
# 界面渲染：操作栏
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_render_message_actions_renders_compact_four_actions(fake_st):
    """正向：操作栏横向紧凑渲染复制、点赞、微信分享与收藏四个入口。"""
    message_actions.render_message_actions(
        chat_id=1,
        message_index=1,
        chat_title="Chat A",
        content="助手回答",
    )

    assert fake_st.container_calls[0]["horizontal"] is True
    assert fake_st.container_calls[0]["gap"] == "small"
    assert fake_st.container_calls[0]["vertical_alignment"] == "center"
    assert len(fake_st.html_calls) == 1
    html_call = fake_st.html_calls[0]
    assert html_call["unsafe_allow_javascript"] is True
    assert html_call["width"] == "content"
    assert "助手回答" in html_call["body"]

    key = message_actions.build_message_key(1, 1, "助手回答")
    assert [call["label"] for call in fake_st.button_calls] == ["点赞", "收藏"]
    assert fake_st.button_calls[0]["key"] == f"like_{key}"
    assert fake_st.button_calls[1]["key"] == f"favorite_{key}"
    assert fake_st.popover_calls == [
        {"label": "分享到微信", "key": f"share_{key}", "icon": ":material/share:"}
    ]
    # 分享面板内展示分享文案与分享链接（均带 st.code 一键复制按钮）
    assert len(fake_st.code_calls) == 2
    assert fake_st.code_calls[0]["body"].endswith("助手回答")
    assert fake_st.code_calls[1]["body"].startswith(
        f"{message_actions.DEFAULT_SHARE_BASE_URL}/?share="
    )
    assert fake_st.error_values == []
    assert fake_st.warning_values == []


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_render_message_actions_like_toggle_and_rerun(fake_st):
    """正向：点击点赞按钮切换为已赞并触发 rerun，再次点击可取消。"""
    key = message_actions.build_message_key(1, 1, "answer")
    fake_st.button_responses[f"like_{key}"] = True

    with pytest.raises(RerunTriggered):
        message_actions.render_message_actions(
            chat_id=1, message_index=1, chat_title="Chat", content="answer"
        )
    assert message_actions.is_liked(fake_st.session_state, key) is True
    assert fake_st.rerun_calls == 1

    # 已点赞状态时按钮展示「已赞」与 primary 样式
    fake_st.button_calls.clear()
    fake_st.button_responses[f"like_{key}"] = False
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content="answer"
    )
    liked_call = [c for c in fake_st.button_calls if c["key"] == f"like_{key}"][0]
    assert liked_call["label"] == "已赞"
    assert liked_call["type"] == "primary"
    assert liked_call["help"] == "点击取消点赞"

    # 再次点击取消点赞并 rerun，状态恢复未赞、按钮恢复「点赞」
    fake_st.button_responses[f"like_{key}"] = True
    with pytest.raises(RerunTriggered):
        message_actions.render_message_actions(
            chat_id=1, message_index=1, chat_title="Chat", content="answer"
        )
    assert message_actions.is_liked(fake_st.session_state, key) is False

    fake_st.button_calls.clear()
    fake_st.button_responses[f"like_{key}"] = False
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content="answer"
    )
    unliked_call = [c for c in fake_st.button_calls if c["key"] == f"like_{key}"][0]
    assert unliked_call["label"] == "点赞"
    assert unliked_call["type"] == "secondary"


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_like_toggle_failure_shows_friendly_error(fake_st, monkeypatch):
    """异常：点赞状态写入失败时展示友好错误提示且不触发 rerun。"""
    key = message_actions.build_message_key(1, 1, "answer")
    fake_st.button_responses[f"like_{key}"] = True

    def broken_toggle(state, message_key):
        """模拟会话状态写入异常。"""
        raise RuntimeError("session storage failed")

    monkeypatch.setattr(message_actions, "toggle_like", broken_toggle)
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content="answer"
    )
    assert fake_st.error_values == [message_actions.LIKE_SAVE_ERROR_TEXT]
    assert fake_st.rerun_calls == 0


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_render_message_actions_favorite_toggle_and_rerun(fake_st):
    """正向：点击收藏加入收藏列表并 rerun，已收藏状态展示「已收藏」。"""
    key = message_actions.build_message_key(1, 1, "answer")
    fake_st.button_responses[f"favorite_{key}"] = True

    with pytest.raises(RerunTriggered):
        message_actions.render_message_actions(
            chat_id=1, message_index=1, chat_title="Chat A", content="answer"
        )
    assert message_actions.is_favorited(fake_st.session_state, key) is True
    favorites = message_actions.get_favorites(fake_st.session_state)
    assert favorites[0]["content"] == "answer"
    assert favorites[0]["chat_title"] == "Chat A"
    assert fake_st.rerun_calls == 1

    # 已收藏状态再次渲染：按钮切换为「已收藏」/ primary / 取消收藏提示
    fake_st.button_responses[f"favorite_{key}"] = False
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat A", content="answer"
    )
    fav_call = [c for c in fake_st.button_calls if c["key"] == f"favorite_{key}"][-1]
    assert fav_call["label"] == "已收藏"
    assert fav_call["type"] == "primary"
    assert fav_call["help"] == "点击取消收藏"
    assert fav_call["icon"] == ":material/bookmark:"


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_favorite_toggle_failure_shows_friendly_error(fake_st, monkeypatch):
    """异常：收藏写入失败时展示友好错误提示且不触发 rerun。"""
    key = message_actions.build_message_key(1, 1, "answer")
    fake_st.button_responses[f"favorite_{key}"] = True

    def broken_toggle(*args, **kwargs):
        """模拟收藏存储异常。"""
        raise RuntimeError("favorite storage failed")

    monkeypatch.setattr(message_actions, "toggle_favorite", broken_toggle)
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content="answer"
    )
    assert fake_st.error_values == [message_actions.FAVORITE_SAVE_ERROR_TEXT]
    assert fake_st.rerun_calls == 0


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_share_popover_handles_long_answer_with_friendly_warning(fake_st):
    """边界：回答过长无法生成链接时仅展示分享文案，并对链接给出友好提示。"""
    # 约 9000 个中文字符编码后超过 8000 字符链接上限
    long_content = "长回答" * 3000
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content=long_content
    )
    # 分享文案仍生成，链接超长被拦截并给出 warning
    assert len(fake_st.code_calls) == 1
    assert fake_st.code_calls[0]["body"].endswith(long_content)
    assert fake_st.warning_values
    assert "改用分享文案" in fake_st.warning_values[0]


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_share_popover_handles_invalid_base_url_and_empty_content(
    fake_st, monkeypatch
):
    """异常：基础地址非法或回答为空时分享入口展示友好提示而不崩溃。"""
    monkeypatch.setenv(message_actions.SHARE_BASE_URL_ENV, "ftp://bad-host")
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content="正常回答"
    )
    assert len(fake_st.code_calls) == 1  # 仅分享文案成功生成
    assert "基础地址配置无效" in fake_st.warning_values[-1]

    # 空内容时分享文案与链接都无法生成，应给出两条 warning 且不输出 code
    fake_st.code_calls.clear()
    fake_st.warning_values.clear()
    monkeypatch.delenv(message_actions.SHARE_BASE_URL_ENV, raising=False)
    message_actions.render_message_actions(
        chat_id=1, message_index=1, chat_title="Chat", content="   "
    )
    assert fake_st.code_calls == []
    assert len(fake_st.warning_values) == 2


# ---------------------------------------------------------------------------
# 界面渲染：收藏夹侧边栏
# ---------------------------------------------------------------------------
@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_render_favorites_sidebar_empty_state(fake_st):
    """边界：无收藏时侧边栏仅展示空状态文案，不渲染折叠项。"""
    message_actions.render_favorites_sidebar()
    assert fake_st.writes == ["### 收藏夹（0）", "暂无收藏内容"]
    assert fake_st.expander_calls == []


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_render_favorites_sidebar_lists_items_and_previews(fake_st):
    """正向：收藏夹展示完整内容、来源会话，并处理空内容与缺省字段。"""
    long_content = "第一行内容\n" + "很长的回答" * 10
    fake_st.session_state[message_actions.FAVORITES_STATE_KEY] = [
        {
            "message_key": "k1",
            "chat_title": "Chat A",
            "saved_at": "2026-12-20 10:00",
            "content": long_content,
        },
        {
            "message_key": "k2",
            "content": "",
        },
    ]
    message_actions.render_favorites_sidebar()

    assert fake_st.writes[0] == "### 收藏夹（2）"
    labels = [call["label"] for call in fake_st.expander_calls]
    assert labels[0].startswith("第一行内容 很长的回答")
    assert labels[0].endswith("… · 2026-12-20 10:00")
    assert labels[1] == "（空内容）"
    assert fake_st.markdown_values[0] == long_content
    assert "来源：Chat A" in fake_st.writes
    assert "来源：对话" in fake_st.writes


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_render_favorites_sidebar_remove_item(fake_st):
    """正向：点击取消收藏移除条目并触发 rerun。"""
    fake_st.session_state[message_actions.FAVORITES_STATE_KEY] = [
        {
            "message_key": "k1",
            "chat_title": "Chat A",
            "saved_at": "2026-12-20 10:00",
            "content": "answer",
        }
    ]
    fake_st.button_responses["remove_favorite_k1"] = True

    with pytest.raises(RerunTriggered):
        message_actions.render_favorites_sidebar()
    assert fake_st.session_state[message_actions.FAVORITES_STATE_KEY] == []
    assert fake_st.rerun_calls == 1


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_render_favorites_sidebar_remove_failures(fake_st, monkeypatch):
    """异常：取消收藏写入异常或条目已不存在时给出友好提示。"""
    fake_st.session_state[message_actions.FAVORITES_STATE_KEY] = [
        {"message_key": "k1", "chat_title": "Chat", "content": "answer"}
    ]
    fake_st.button_responses["remove_favorite_k1"] = True

    def broken_remove(state, key):
        """模拟取消收藏写入异常。"""
        raise RuntimeError("cannot update favorites")

    monkeypatch.setattr(message_actions, "remove_favorite", broken_remove)
    message_actions.render_favorites_sidebar()
    assert fake_st.error_values == [message_actions.UNFAVORITE_ERROR_TEXT]
    assert fake_st.rerun_calls == 0

    fake_st.error_values.clear()
    monkeypatch.setattr(message_actions, "remove_favorite", lambda state, key: False)
    message_actions.render_favorites_sidebar()
    assert fake_st.warning_values == [message_actions.FAVORITE_MISSING_TEXT]
    assert fake_st.rerun_calls == 0


# ---------------------------------------------------------------------------
# 界面渲染：分享链接只读展示
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_render_shared_answer_valid_token(fake_st):
    """正向：合法分享令牌以只读展开容器展示完整回答。"""
    token = _token("来自好友的回答")
    message_actions.render_shared_answer(token)
    assert fake_st.expander_calls == [
        {"label": "来自好友分享的研究回答", "expanded": True}
    ]
    assert fake_st.markdown_values == ["来自好友的回答"]
    assert fake_st.warning_values == []

    # 重复查询参数以列表形式传入时取第一个令牌
    fake_st.markdown_values.clear()
    message_actions.render_shared_answer([token])
    assert fake_st.markdown_values == ["来自好友的回答"]


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_render_shared_answer_ignores_missing_param_and_warns_invalid(fake_st):
    """边界：无分享参数时静默返回；空/非字符串/损坏令牌给出友好提示。"""
    message_actions.render_shared_answer(None)
    message_actions.render_shared_answer([])
    assert fake_st.warning_values == []
    assert fake_st.expander_calls == []

    message_actions.render_shared_answer("")
    message_actions.render_shared_answer(123)
    message_actions.render_shared_answer(["", "extra"])
    message_actions.render_shared_answer("not@@valid")
    # 前三类空/非字符串令牌直接提示无效，最后一类非法字符进入解码分支后提示无法打开
    assert len(fake_st.warning_values) == 4
    assert fake_st.warning_values[0] == "分享链接无效或已损坏，无法加载分享内容。"
    assert fake_st.warning_values[2] == "分享链接无效或已损坏，无法加载分享内容。"
    assert fake_st.warning_values[3].startswith("无法打开分享内容：")
    assert fake_st.expander_calls == []
