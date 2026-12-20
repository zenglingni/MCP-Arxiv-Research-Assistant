"""MCP Arxiv Research Assistant 的 Streamlit 聊天界面。

界面维护多会话聊天状态，并将用户输入转发到 FastAPI ``/research`` 接口。
辅助函数均为纯函数，可在不启动 Streamlit 服务的情况下单独单测；
``main`` 仅作为轻量的界面渲染层。
"""

from __future__ import annotations

import datetime
from typing import Any

import requests
import streamlit as st

from app_config import get_env_float, get_env_str

DEFAULT_API_URL = "http://localhost:8080/research"
# 前端读超时应大于后端 RESEARCH_TIMEOUT（默认 120 秒），这样后端超时后
# 返回的 502 错误详情能先被前端接收并展示，而不是先触发前端的 Read timed out。
DEFAULT_REQUEST_TIMEOUT = 300.0

API_URL = get_env_str("RESEARCH_API_URL", DEFAULT_API_URL)
REQUEST_TIMEOUT = get_env_float(
    "RESEARCH_API_TIMEOUT", DEFAULT_REQUEST_TIMEOUT, minimum=1.0
)


def query_research_assistant(
    prompt: str,
    *,
    api_url: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any] | None:
    """向 FastAPI 后端发送一次研究请求。

    成功时返回解析后的 JSON 字典；失败时展示对用户友好的错误提示并返回
    ``None``。网络异常、HTTP 错误状态码、非法 JSON 以及非对象负载均已兼容，
    并且请求始终携带显式超时，避免工作线程无限挂起。
    """
    url = api_url or API_URL
    request_timeout = REQUEST_TIMEOUT if timeout is None else timeout
    try:
        response = requests.post(
            url,
            headers={"accept": "application/json"},
            json={"prompt": prompt},
            timeout=request_timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.RequestException as exc:
        st.error(f"Error connecting to API: {exc}")
        return None
    except ValueError as exc:
        st.error(f"Invalid response from API: {exc}")
        return None
    if not isinstance(payload, dict):
        st.error("Invalid response from API: expected a JSON object.")
        return None
    return payload


def build_message_history(messages: list[dict[str, Any]]) -> str:
    """将聊天历史展平为发给 Agent 的单个提示字符串。"""
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).capitalize()
        content = str(message.get("content", ""))
        lines.append(f"{role}:\n{content}")
    return "\n".join(lines)


def extract_ai_response(payload: dict[str, Any] | None) -> str:
    """从 ``/research`` 响应中提取并拼接所有 ``ai`` 消息。"""
    if not payload:
        return ""
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for msg_type, content in message.items():
            if msg_type == "ai" and isinstance(content, str) and content:
                parts.append(content)
    return "\n\n".join(parts)


def error_detail(payload: dict[str, Any]) -> str:
    """从 API 错误响应体中提取可读的错误提示。"""
    detail = payload.get("detail")
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list):
        messages = [
            str(item["msg"])
            for item in detail
            if isinstance(item, dict) and item.get("msg")
        ]
        if messages:
            return "; ".join(messages)
    return "The research assistant returned an unexpected response."


def main() -> None:
    """渲染多会话 Streamlit 应用界面。"""
    st.set_page_config(page_title="Research Assistant", layout="wide")
    st.title("Research Assistant")

    # 初始化聊天历史结构
    if "chats" not in st.session_state:
        st.session_state.chats = {
            1: {"title": "New Chat", "messages": []}
        }

    # 记录当前激活会话 ID
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = 1

    # 记录下一个待分配的会话 ID
    if "next_chat_id" not in st.session_state:
        st.session_state.next_chat_id = 2

    # 侧边栏导航
    with st.sidebar:
        # 新建会话按钮
        if st.button("New Chat", key="new_chat_btn"):
            new_id = st.session_state.next_chat_id
            timestamp = datetime.datetime.now().strftime("%H:%M")
            st.session_state.chats[new_id] = {
                "title": f"Chat {new_id} ({timestamp})",
                "messages": [],
            }
            st.session_state.active_chat_id = new_id
            st.session_state.next_chat_id += 1
            st.rerun()

        # 清空当前会话按钮
        if st.button("Clear Current Chat"):
            st.session_state.chats[st.session_state.active_chat_id]["messages"] = []
            st.rerun()

        # 展示可用会话列表
        st.write("### Your Chats")

        chat_options = {
            str(chat_id): chat_data["title"]
            for chat_id, chat_data in st.session_state.chats.items()
        }
        chat_ids = list(chat_options.keys())
        active_chat_key = str(st.session_state.active_chat_id)
        if active_chat_key not in chat_options:
            # 会话状态损坏时的降级恢复处理。
            active_chat_key = chat_ids[0]
            st.session_state.active_chat_id = int(active_chat_key)

        selected_chat = st.radio(
            "Select a chat:",
            options=chat_ids,
            format_func=lambda x: chat_options[x],
            label_visibility="collapsed",
            index=chat_ids.index(active_chat_key),
        )

        # 用户切换会话时更新激活会话 ID
        if int(selected_chat) != st.session_state.active_chat_id:
            st.session_state.active_chat_id = int(selected_chat)
            st.rerun()

    # 获取当前会话数据
    current_chat = st.session_state.chats[st.session_state.active_chat_id]
    current_messages = current_chat["messages"]

    # 展示当前会话的全部消息
    for message in current_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 聊天输入框
    if prompt := st.chat_input("Ask a research question..."):
        # 将用户消息写入聊天历史
        current_messages.append({"role": "user", "content": prompt})

        # 展示用户消息
        with st.chat_message("user"):
            st.markdown(prompt)

        # 处理助手响应
        with st.chat_message("assistant"):
            with st.spinner("Researching..."):
                if len(current_messages) == 1:
                    response = query_research_assistant(prompt)
                else:
                    response = query_research_assistant(
                        build_message_history(current_messages)
                    )

                if response:
                    full_response = extract_ai_response(response)
                    if full_response:
                        st.markdown(full_response)
                        current_messages.append(
                            {"role": "assistant", "content": full_response}
                        )
                    else:
                        st.error(error_detail(response))

    st.caption("MCP Arxiv Research Assistant")


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    main()
