"""streamlit_app.main 界面流程单元测试。

使用 ``tests/fixtures/fake_streamlit.py`` 提供的轻量运行时替身，
在不启动 Streamlit 服务/浏览器的情况下验证会话初始化、新建/清空/切换会话、
状态损坏降级恢复、首轮与多轮对话、API 异常提示等界面逻辑。
"""

from __future__ import annotations

import pytest

import message_actions
import streamlit_app
from tests.fixtures.fake_streamlit import FakeStreamlit, RerunTriggered

pytestmark = pytest.mark.unit


class UISession:
    """测试辅助类：管理 FakeStreamlit 实例并在每次 reset 时注入 streamlit_app.st。"""

    def __init__(self, monkeypatch) -> None:
        """注入 FakeStreamlit 到主界面与操作模块，便于后续测试驱动 main。"""
        self._monkeypatch = monkeypatch
        self.fake = FakeStreamlit()
        self._install(self.fake)

    def _install(self, fake: FakeStreamlit) -> None:
        """将同一个 FakeStreamlit 实例同时注入主界面与回答操作模块。"""
        self._monkeypatch.setattr(streamlit_app, "st", fake)
        self._monkeypatch.setattr(message_actions, "st", fake)

    def reset(self, state: dict | None = None) -> FakeStreamlit:
        """创建干净状态并返回 FakeStreamlit 实例。"""
        self.fake = FakeStreamlit(state)
        self._install(self.fake)
        return self.fake


@pytest.fixture
def ui(monkeypatch):
    """注入 FakeStreamlit，返回可重置的 UISession 辅助对象。"""
    return UISession(monkeypatch)


# ---------------------------------------------------------------------------
# 会话初始化与管理
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_initializes_default_state(ui):
    """正向：首次运行时初始化默认会话、激活会话 ID 与下一个会话 ID。"""
    fake = ui.reset()
    streamlit_app.main()

    state = fake.session_state.to_dict()
    assert state["chats"] == {1: {"title": "新对话", "messages": []}}
    assert state["active_chat_id"] == 1
    assert state["next_chat_id"] == 2
    assert fake.page_configs == [
        {"page_title": "arXiv 研究助手", "layout": "wide"}
    ]
    assert fake.titles == ["arXiv 研究助手"]
    assert fake.captions == [
        streamlit_app.PAGE_DESCRIPTION,
        streamlit_app.FOOTER_CAPTION,
    ]
    assert fake.chat_input_calls == [streamlit_app.CHAT_INPUT_PLACEHOLDER]
    # 统一注入青春活力主题样式，并确认侧边栏、单选与空状态文案均为简体中文
    assert fake.style_blocks == [streamlit_app.THEME_CSS]
    assert [call["label"] for call in fake.button_calls] == ["新建对话", "清空当前对话"]
    assert fake.radio_calls[0]["label"] == "选择对话："
    assert fake.writes == ["### 我的对话", "### 收藏夹（0）", "暂无收藏内容"]
    assert fake.info_values == [streamlit_app.EMPTY_CHAT_HINT]
    assert "输入你的研究问题" in streamlit_app.CHAT_INPUT_PLACEHOLDER


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_new_chat_button_creates_and_activates_chat(ui):
    """正向：点击「新建对话」创建新会话、更新激活 ID 并触发 rerun。"""
    fake = ui.reset()
    fake.button_responses["new_chat_btn"] = True

    with pytest.raises(RerunTriggered):
        streamlit_app.main()

    state = fake.session_state.to_dict()
    assert set(state["chats"]) == {1, 2}
    assert state["chats"][2]["messages"] == []
    assert state["chats"][2]["title"].startswith("对话 2（")
    assert state["active_chat_id"] == 2
    assert state["next_chat_id"] == 3
    assert fake.rerun_calls == 1


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_main_clear_current_chat_button(ui):
    """边界：点击「清空当前对话」仅清空当前会话消息并 rerun。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [{"role": "user", "content": "old message"}],
                },
                2: {
                    "title": "Chat B",
                    "messages": [{"role": "user", "content": "keep me"}],
                },
            },
            "active_chat_id": 1,
            "next_chat_id": 3,
        }
    )
    fake.button_responses["clear_chat_btn"] = True

    with pytest.raises(RerunTriggered):
        streamlit_app.main()

    chats = fake.session_state.chats
    assert chats[1]["messages"] == []
    assert chats[2]["messages"] == [{"role": "user", "content": "keep me"}]
    assert fake.rerun_calls == 1


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_switching_chat_via_radio_updates_active_id(ui):
    """正向：侧边栏选择其他会话时更新 active_chat_id 并 rerun。"""
    fake = ui.reset(
        {
            "chats": {
                1: {"title": "Chat A", "messages": []},
                2: {
                    "title": "Chat B",
                    "messages": [{"role": "assistant", "content": "history B"}],
                },
            },
            "active_chat_id": 1,
            "next_chat_id": 3,
        }
    )
    fake.radio_value = "2"

    with pytest.raises(RerunTriggered):
        streamlit_app.main()

    assert fake.session_state.active_chat_id == 2
    assert fake.rerun_calls == 1
    assert fake.radio_calls[0]["rendered"] in {"Chat A", "Chat B"}


@pytest.mark.boundary
def test_main_recovers_from_corrupted_active_chat_id(ui):
    """边界：active_chat_id 指向不存在会话时降级为第一个可用会话且不崩溃。"""
    fake = ui.reset(
        {
            "chats": {
                1: {"title": "Chat A", "messages": []},
                2: {"title": "Chat B", "messages": []},
            },
            "active_chat_id": 99,
            "next_chat_id": 3,
        }
    )

    streamlit_app.main()

    assert fake.session_state.active_chat_id == 1
    assert fake.rerun_calls == 0
    radio_call = fake.radio_calls[0]
    assert radio_call["options"] == ["1", "2"]
    assert radio_call["index"] == 0
    assert radio_call["rendered"] == "Chat A"


@pytest.mark.boundary
def test_main_renders_existing_message_history(ui):
    """边界：进入已有消息的会话时按角色重新渲染历史消息。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [
                        {"role": "user", "content": "question"},
                        {"role": "assistant", "content": "answer"},
                    ],
                }
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
        }
    )

    streamlit_app.main()

    assert fake.chat_message_roles == ["user", "assistant"]
    assert fake.markdown_values == ["question", "answer"]


# ---------------------------------------------------------------------------
# 对话流程
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_first_turn_sends_raw_prompt_and_renders_answer(ui, monkeypatch):
    """正向：首轮对话直接发送原始 prompt，渲染并保存 AI 回复。"""
    fake = ui.reset()
    captured: list[str] = []

    def fake_query(prompt):
        """记录首轮发送的 prompt 并返回固定 AI 回复。"""
        captured.append(prompt)
        return {"messages": [{"ai": "Transformer answer"}]}

    monkeypatch.setattr(streamlit_app, "query_research_assistant", fake_query)
    fake.chat_input_value = "What is attention?"

    streamlit_app.main()

    assert captured == ["What is attention?"]
    assert fake.markdown_values == ["What is attention?", "Transformer answer"]
    assert fake.chat_message_roles[-2:] == ["user", "assistant"]
    assert fake.spinner_labels == ["正在检索论文并组织回答…"]
    # 提交问题后不再展示空状态提示
    assert fake.info_values == []
    assert fake.session_state.chats[1]["messages"] == [
        {"role": "user", "content": "What is attention?"},
        {"role": "assistant", "content": "Transformer answer"},
    ]
    assert fake.error_values == []


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_follow_up_turn_sends_flattened_history(ui, monkeypatch):
    """正向：多轮对话时将完整历史展平后发送，并追加新的 AI 回复。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [
                        {"role": "user", "content": "q1"},
                        {"role": "assistant", "content": "a1"},
                    ],
                }
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
        }
    )
    captured: list[str] = []

    def fake_query(prompt):
        """记录多轮展平后的 prompt 并返回新的 AI 回复。"""
        captured.append(prompt)
        return {"messages": [{"ai": "a2"}]}

    monkeypatch.setattr(streamlit_app, "query_research_assistant", fake_query)
    fake.chat_input_value = "q2"

    streamlit_app.main()

    assert captured == ["User:\nq1\nAssistant:\na1\nUser:\nq2"]
    assert fake.session_state.chats[1]["messages"][-1] == {
        "role": "assistant",
        "content": "a2",
    }


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_main_follow_up_trims_old_history_to_budget(ui, monkeypatch):
    """边界：多轮历史超过前端预算时丢弃较早消息，仅发送最近上下文。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [
                        {"role": "assistant", "content": "x" * 100},
                        {"role": "assistant", "content": "recent"},
                    ],
                }
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
        }
    )
    monkeypatch.setattr(streamlit_app, "MAX_HISTORY_CHARS", 40)
    captured: list[str] = []

    def fake_query(prompt):
        """记录裁剪后的历史 prompt 并返回新的 AI 回复。"""
        captured.append(prompt)
        return {"messages": [{"ai": "a2"}]}

    monkeypatch.setattr(streamlit_app, "query_research_assistant", fake_query)
    fake.chat_input_value = "q2"

    streamlit_app.main()

    assert captured == ["Assistant:\nrecent\nUser:\nq2"]
    assert len(captured[0]) <= 40


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_main_empty_ai_response_shows_error_detail(ui, monkeypatch):
    """边界/异常：后端返回空 AI 消息时展示错误提示且不写入助手消息。"""
    fake = ui.reset()
    monkeypatch.setattr(
        streamlit_app,
        "query_research_assistant",
        lambda prompt: {"messages": [{"human": "q"}, {"ai": ""}]},
    )
    fake.chat_input_value = "question"

    streamlit_app.main()

    assert fake.error_values == [
        "研究助手返回了未预期的响应，请稍后重试。"
    ]
    messages = fake.session_state.chats[1]["messages"]
    assert messages == [{"role": "user", "content": "question"}]


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_main_shows_detail_when_assistant_fails(ui, monkeypatch):
    """异常：后端错误响应中的 detail 被展示，助手消息不被追加。"""
    fake = ui.reset()
    monkeypatch.setattr(
        streamlit_app,
        "query_research_assistant",
        lambda prompt: {"detail": "Failed to process the research request."},
    )
    fake.chat_input_value = "question"

    streamlit_app.main()

    assert fake.error_values == ["研究请求处理失败，请稍后重试。"]
    assert fake.session_state.chats[1]["messages"] == [
        {"role": "user", "content": "question"}
    ]


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_main_handles_none_response_without_appending_assistant(ui, monkeypatch):
    """异常：请求返回 None（连接/解析失败）时仅保留用户消息，不追加助手消息。"""
    fake = ui.reset()
    monkeypatch.setattr(
        streamlit_app, "query_research_assistant", lambda prompt: None
    )
    fake.chat_input_value = "question"

    streamlit_app.main()

    # query_research_assistant 自身已通过 st.error 提示，main 不再重复报错
    assert fake.error_values == []
    assert fake.session_state.chats[1]["messages"] == [
        {"role": "user", "content": "question"}
    ]
    assert fake.markdown_values == ["question"]


# ---------------------------------------------------------------------------
# 助手回答操作功能模块
# ---------------------------------------------------------------------------
def _action_button_keys(fake: FakeStreamlit) -> list[str]:
    """筛选出回答操作栏点赞/收藏按钮的 key，排除侧边栏按钮。"""
    return [
        call["key"]
        for call in fake.button_calls
        if call.get("key")
        and (
            call["key"].startswith("like_")
            or call["key"].startswith("favorite_")
        )
    ]


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_renders_actions_only_for_assistant_messages(ui):
    """正向：仅助手回答下方渲染操作栏，用户消息不渲染。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [
                        {"role": "user", "content": "question 1"},
                        {"role": "assistant", "content": "answer 1"},
                        {"role": "user", "content": "question 2"},
                        {"role": "assistant", "content": "answer 2"},
                    ],
                }
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
        }
    )

    streamlit_app.main()

    # 两条助手回答各渲染一个复制片段和一个微信分享入口
    assert len(fake.html_calls) == 2
    assert all(call["unsafe_allow_javascript"] for call in fake.html_calls)
    assert [call["label"] for call in fake.popover_calls] == [
        "分享到微信",
        "分享到微信",
    ]
    assert all(call["horizontal"] for call in fake.container_calls)
    assert len(fake.container_calls) == 2

    expected_keys = []
    for index, content in ((1, "answer 1"), (3, "answer 2")):
        key = message_actions.build_message_key(1, index, content)
        expected_keys.extend([f"like_{key}", f"favorite_{key}"])
    assert _action_button_keys(fake) == expected_keys
    # 原有消息渲染不受影响
    assert fake.markdown_values == [
        "question 1",
        "answer 1",
        "question 2",
        "answer 2",
    ]


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_main_user_message_only_has_no_action_bar(ui):
    """边界：仅有用户消息时不渲染任何助手操作入口。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [{"role": "user", "content": "question"}],
                }
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
        }
    )

    streamlit_app.main()

    assert fake.html_calls == []
    assert fake.popover_calls == []
    assert fake.container_calls == []
    assert _action_button_keys(fake) == []


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_new_assistant_response_renders_actions(ui, monkeypatch):
    """正向：新生成的助手回答末尾立即渲染操作栏，且不改变历史消息结构。"""
    fake = ui.reset()
    monkeypatch.setattr(
        streamlit_app,
        "query_research_assistant",
        lambda prompt: {"messages": [{"ai": "fresh answer"}]},
    )
    fake.chat_input_value = "fresh question"

    streamlit_app.main()

    key = message_actions.build_message_key(1, 1, "fresh answer")
    assert _action_button_keys(fake) == [f"like_{key}", f"favorite_{key}"]
    assert len(fake.html_calls) == 1
    assert "fresh answer" in fake.html_calls[0]["body"]
    assert [call["label"] for call in fake.popover_calls] == ["分享到微信"]
    assert fake.session_state.chats[1]["messages"] == [
        {"role": "user", "content": "fresh question"},
        {"role": "assistant", "content": "fresh answer"},
    ]


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_like_and_favorite_toggles_update_state(ui):
    """正向：在聊天界面点击点赞/收藏后状态被记录并触发 rerun。"""
    fake = ui.reset(
        {
            "chats": {
                1: {
                    "title": "Chat A",
                    "messages": [
                        {"role": "user", "content": "question"},
                        {"role": "assistant", "content": "answer"},
                    ],
                }
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
        }
    )
    key = message_actions.build_message_key(1, 1, "answer")
    fake.button_responses[f"like_{key}"] = True

    with pytest.raises(RerunTriggered):
        streamlit_app.main()
    assert message_actions.is_liked(fake.session_state, key) is True

    fake.button_responses[f"like_{key}"] = False
    fake.button_responses[f"favorite_{key}"] = True
    with pytest.raises(RerunTriggered):
        streamlit_app.main()
    assert message_actions.is_favorited(fake.session_state, key) is True
    assert fake.session_state.favorite_messages[0]["content"] == "answer"


@pytest.mark.positive
@pytest.mark.core_path("ui_chat")
def test_main_renders_favorites_sidebar_and_shared_answer(ui):
    """正向：侧边栏可查看已收藏内容，分享参数可在页面顶部只读展示。"""
    favorite = {
        "message_key": "1-1-abc",
        "chat_id": 1,
        "chat_title": "Chat A",
        "content": "已收藏的完整回答",
        "saved_at": "2026-12-20 10:00",
    }
    fake = ui.reset(
        {
            "chats": {
                1: {"title": "Chat A", "messages": []},
            },
            "active_chat_id": 1,
            "next_chat_id": 2,
            "favorite_messages": [favorite],
        }
    )
    fake.query_params = {"share": message_actions.encode_share_content("分享回答")}

    streamlit_app.main()

    assert "### 收藏夹（1）" in fake.writes
    assert fake.expander_calls[0]["label"] == "来自好友分享的研究回答"
    assert fake.expander_calls[1]["label"].endswith("2026-12-20 10:00")
    assert fake.markdown_values == ["分享回答", "已收藏的完整回答"]


@pytest.mark.error
@pytest.mark.core_path("ui_chat")
def test_main_invalid_shared_token_shows_warning(ui):
    """异常：分享参数损坏时给出友好提示而不影响正常聊天界面。"""
    fake = ui.reset()
    fake.query_params = {"share": "not@@valid"}

    streamlit_app.main()

    assert fake.warning_values
    assert fake.warning_values[0].startswith("无法打开分享内容：")
    assert fake.chat_input_calls == [streamlit_app.CHAT_INPUT_PLACEHOLDER]
    assert fake.error_values == []
