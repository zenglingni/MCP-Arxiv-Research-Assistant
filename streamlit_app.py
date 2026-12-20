"""MCP Arxiv Research Assistant 的 Streamlit 聊天界面。

界面维护多会话聊天状态，并将用户输入转发到 FastAPI ``/research`` 接口。
辅助函数均为纯函数，可在不启动 Streamlit 服务的情况下单独单测；
``main`` 仅作为轻量的界面渲染层。

多轮对话与错误展示约束：
* 首轮直接发送用户原始输入；后续轮次将历史展平为单个 prompt，并按
  ``MAX_HISTORY_CHARS``（30000）从最新消息向前裁剪，低于后端
  ``client_server.MAX_PROMPT_LENGTH``（32000），避免长会话触发 422；
* 后端返回 4xx/5xx 时优先解析响应体中的 ``detail``（兼容 FastAPI 422
  错误列表）并展示给用户，解析失败才回退到底层异常文本；
* 所有 ``requests.post`` 调用都带显式超时（默认 300 秒，大于后端 120 秒）。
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
# 后端单次 /research 的 prompt 上限（client_server.MAX_PROMPT_LENGTH）为 32000。
# 多轮会话会把聊天历史展平后发送，这里预留 2000 字符余量并自动裁剪较早历史，
# 避免历史持续增长后触发后端 422。
MAX_HISTORY_CHARS = 30000

# 前端请求配置：API_URL 与 REQUEST_TIMEOUT 均支持环境变量覆盖，
# 便于 Docker / 不同主机部署时无需修改代码。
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
    并且请求始终携带显式超时，避免工作线程无限挂起。HTTP 4xx/5xx 会优先
    展示后端返回的可读 ``detail``（如 422 校验错误、502 脱敏错误），无法解析
    时再回退到底层异常文本。
    """
    url = api_url or API_URL
    request_timeout = REQUEST_TIMEOUT if timeout is None else timeout
    try:
        # 显式传入 timeout，防止工作线程在网络异常时无限等待；
        # headers 声明期望 JSON 响应，后端的错误 detail 也以 JSON 返回。
        response = requests.post(
            url,
            headers={"accept": "application/json"},
            json={"prompt": prompt},
            timeout=request_timeout,
        )
        # 非 2xx 状态码在此抛出 HTTPError（部分测试替身会把 response 挂到异常上）。
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.HTTPError as exc:
        # 优先展示后端可读错误：FastAPI 校验错误 detail 为列表，业务错误为字符串；
        # 若响应体不可读（无 response / 非 JSON / 无 detail），回退到底层异常文本。
        error_response = getattr(exc, "response", None)
        detail: str | None = None
        if error_response is not None:
            try:
                detail = _detail_from_payload(error_response.json())
            except ValueError:
                detail = None
        st.error(f"Error connecting to API: {detail or exc}")
        return None
    except requests.exceptions.RequestException as exc:
        # 覆盖连接失败、读写超时、DNS 错误等网络层异常。
        st.error(f"Error connecting to API: {exc}")
        return None
    except ValueError as exc:
        # response.json() 在响应体不是合法 JSON 时抛出 ValueError。
        st.error(f"Invalid response from API: {exc}")
        return None
    if not isinstance(payload, dict):
        # 接口契约要求返回 JSON 对象；数组/标量等异常负载直接拒绝。
        st.error("Invalid response from API: expected a JSON object.")
        return None
    return payload


def build_message_history(
    messages: list[dict[str, Any]], *, max_chars: int | None = None
) -> str:
    """将聊天历史展平为发给 Agent 的单个提示字符串。

    指定 ``max_chars`` 时，从最新消息向前保留连续的最近历史，使拼接结果不
    超过上限；若最新一条消息本身已超出上限，仍原样返回最新一条（交由后端
    返回可读的 422 校验提示），避免发送空 prompt 或丢失用户当前问题。
    """
    entries: list[str] = []
    for message in messages:
        # 统一格式为 ``Role:\ncontent``；缺失字段使用默认值并强制转字符串，
        # 保证任意历史结构都能被安全展平。
        role = str(message.get("role", "user")).capitalize()
        content = str(message.get("content", ""))
        entries.append(f"{role}:\n{content}")
    if not entries:
        return ""
    if max_chars is None:
        # 未指定预算时保持原有行为：完整拼接全部历史。
        return "\n".join(entries)
    # 从最新一条向前累加长度：extra 包含消息本身与与下一条之间的换行符。
    # 一旦超出预算就停止，确保保留的是“最近的连续历史”而不是跳着保留旧消息。
    kept: list[str] = []
    total = 0
    for entry in reversed(entries):
        extra = len(entry) + (1 if kept else 0)
        if total + extra > max_chars:
            break
        kept.append(entry)
        total += extra
    if not kept:
        # 最新一条消息本身已超出预算：仍原样发送，让后端返回可读的 422 校验提示，
        # 避免向 /research 发送空 prompt。
        return entries[-1]
    kept.reverse()
    return "\n".join(kept)


def extract_ai_response(payload: dict[str, Any] | None) -> str:
    """从 ``/research`` 响应中提取并拼接所有 ``ai`` 消息。

    后端返回格式为 ``{"messages": [{"human": "..."}, {"ai": "..."}]}``；
    仅提取 ``ai`` 角色的非空字符串内容，多个 AI 消息（如工具调用中间步骤）
    用空行分隔，非字典/非字符串条目会被忽略。
    """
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


def _detail_from_payload(payload: Any) -> str | None:
    """从 API 错误响应体中提取可读 detail；结构不匹配时返回 ``None``。

    兼容两类 FastAPI 错误体：
    * 业务错误：``{"detail": "Failed to ..."}`` -> 直接返回字符串；
    * 请求校验错误：``{"detail": [{"msg": "String should have at most ..."}]}`` ->
      提取所有非空 ``msg`` 并用 ``; `` 连接。
    非字典、detail 缺失或类型不符时返回 ``None``，交由调用方回退。
    """
    if not isinstance(payload, dict):
        return None
    detail = payload.get("detail")
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list):
        # 只收集结构合法且 msg 非空的条目，忽略无关字段，保证 UI 不崩溃。
        messages = [
            str(item["msg"])
            for item in detail
            if isinstance(item, dict) and item.get("msg")
        ]
        if messages:
            return "; ".join(messages)
    return None


def error_detail(payload: dict[str, Any]) -> str:
    """从 API 错误响应体中提取可读的错误提示。"""
    # 无法解析出 detail 时使用固定兜底文案，避免向用户展示原始 JSON/异常堆栈。
    return (
        _detail_from_payload(payload)
        or "The research assistant returned an unexpected response."
    )


def main() -> None:
    """渲染多会话 Streamlit 应用界面。"""
    st.set_page_config(page_title="Research Assistant", layout="wide")
    st.title("Research Assistant")

    # 初始化聊天历史结构：每个会话包含标题与消息列表，
    # 使用整数 chat_id 作为稳定 key，避免切换/新建时控件状态错位。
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

    # 侧边栏导航：新建会话、清空当前会话以及会话切换列表。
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
                # 首轮只有用户当前输入，直接发送原始 prompt；
                # 后续轮次把完整历史展平并按 MAX_HISTORY_CHARS 裁剪旧消息，
                # 既保留上下文又避免超过后端 32000 字符上限触发 422。
                if len(current_messages) == 1:
                    response = query_research_assistant(prompt)
                else:
                    response = query_research_assistant(
                        build_message_history(
                            current_messages, max_chars=MAX_HISTORY_CHARS
                        )
                    )

                if response:
                    full_response = extract_ai_response(response)
                    if full_response:
                        # 只在成功拿到非空 AI 文本时写入历史并渲染。
                        st.markdown(full_response)
                        current_messages.append(
                            {"role": "assistant", "content": full_response}
                        )
                    else:
                        # 响应 200 但缺少 ai 消息时展示可读 detail 或兜底提示。
                        st.error(error_detail(response))

    st.caption("MCP Arxiv Research Assistant")


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    main()
