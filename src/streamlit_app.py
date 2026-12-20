"""MCP arXiv 研究助手的 Streamlit 聊天界面。

界面维护多会话聊天状态，并将用户输入转发到 FastAPI ``/research`` 接口。
辅助函数均为纯函数，可在不启动 Streamlit 服务的情况下单独单测；
``main`` 仅作为轻量的界面渲染层。

界面与错误展示约束：
* 所有面向用户的文案统一为简体中文，模型名、arXiv、MCP、URL 等专有名词保留原文；
* 通过 ``THEME_CSS`` 与 ``.streamlit/config.toml`` 统一青春活力主题（青绿主色、
  天蓝辅助色、珊瑚橙与明黄点缀），保证文字对比度与响应式布局；
* 首轮直接发送用户原始输入；后续轮次将历史展平为单个 prompt，并按
  ``MAX_HISTORY_CHARS``（30000）从最新消息向前裁剪，低于后端
  ``client_server.MAX_PROMPT_LENGTH``（32000），避免长会话触发 422；
* 后端返回 4xx/5xx 时优先解析响应体中的 ``detail``（兼容 FastAPI 422
  错误列表）并转换为可读中文展示，解析失败才回退到底层异常文本；
* 所有 ``requests.post`` 调用都带显式超时（默认 300 秒，大于后端 120 秒）。
"""

from __future__ import annotations

import datetime
import re
from typing import Any

import requests
import streamlit as st

from app_config import get_env_float, get_env_str
from message_actions import (
    DEFAULT_CHAT_TITLE,
    render_favorites_sidebar,
    render_message_actions,
    render_shared_answer,
)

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

# ---------------------------------------------------------------------------
# 界面文案（全部为简体中文；arXiv / MCP / URL 等专有名词保留原文）
# ---------------------------------------------------------------------------
PAGE_TITLE = "arXiv 研究助手"
PAGE_DESCRIPTION = "检索 arXiv 论文、解析 PDF 全文，用多轮对话轻松完成文献调研。"
FOOTER_CAPTION = "MCP arXiv 研究助手 · 让论文调研更轻松"
CHAT_INPUT_PLACEHOLDER = "输入你的研究问题，例如：RAG 最新进展有哪些？"
SPINNER_TEXT = "正在检索论文并组织回答…"
EMPTY_CHAT_HINT = "还没有对话记录，输入你的研究问题，开启一场轻松的论文探索吧！"
NEW_CHAT_TITLE = "新对话"

# 统一错误提示文案：后端返回的可读 detail 会优先翻译为中文展示，
# 无法识别的内容原样保留，避免丢失排查线索。
CONNECT_ERROR_PREFIX = "连接研究服务失败："
INVALID_JSON_PREFIX = "研究服务返回了无法解析的响应："
INVALID_PAYLOAD_TEXT = "研究服务返回了无效的响应格式，请稍后重试。"
DEFAULT_ERROR_DETAIL = "研究助手返回了未预期的响应，请稍后重试。"
_API_DETAIL_TRANSLATIONS = {
    # 后端 /research 捕获未知异常后的统一脱敏文案
    "Failed to process the research request.": "研究请求处理失败，请稍后重试。",
    # 请求体中 prompt 为空白字符串时的校验提示
    "`prompt` must not be blank.": "问题内容不能为空。",
    # 请求体中 prompt 非字符串或为空串时的校验提示
    "`prompt` must be a non-empty string.": "问题内容不能为空。",
    # Pydantic 必填字段缺失时返回的通用提示
    "Field required": "缺少必填字段。",
}
# 带动态数字/变量名的后端错误使用正则匹配，再把捕获内容填回中文模板。
_API_DETAIL_PATTERNS = (
    # 自定义校验：`prompt` must be at most N characters long.
    (
        re.compile(r"`prompt` must be at most (\d+) characters long\.?"),
        "问题内容过长，请精简后再试（最多 {0} 个字符）。",
    ),
    # Pydantic v2 字符串超长：String should have at most N characters
    (
        re.compile(r"String should have at most (\d+) characters?"),
        "问题内容过长，请精简后再试（最多 {0} 个字符）。",
    ),
    # Pydantic v2 字符串过短：String should have at least N characters
    (
        re.compile(r"String should have at least (\d+) characters?"),
        "问题内容过短，请至少输入 {0} 个字符。",
    ),
    # app_config 必填环境变量缺失/为空时的配置错误（仅保留变量名，不泄露取值）
    (
        re.compile(
            r"Environment variable '([A-Za-z0-9_]+)' "
            r"(?:is required and cannot be empty|is not set and has no default value)\."
        ),
        "服务配置不完整，请检查环境变量 {0}。",
    ),
)

# 青春活力主题样式：颜色变量与 .streamlit/config.toml 保持一致，
# 集中定义按钮、输入框、卡片、提示框、标签页及悬停/焦点等交互状态。
THEME_CSS = """<style>
:root {
  /* 主题色板：青绿主色、天蓝辅助色、珊瑚橙与明黄点缀，message_actions 复制按钮复用同一组变量 */
  --app-primary: #0d9488;
  --app-primary-strong: #0f766e;
  --app-primary-soft: #ccfbf1;
  --app-sky: #0ea5e9;
  --app-sky-strong: #0369a1;
  --app-sky-soft: #e0f2fe;
  --app-coral: #ff7a59;
  --app-coral-strong: #c2410c;
  --app-sun: #facc15;
  /* 背景、表面与文字：浅色系背景搭配深蓝灰文字，保证对比度 */
  --app-bg: #f5fbff;
  --app-surface: #ffffff;
  --app-surface-soft: #ecfdf9;
  --app-text: #173042;
  --app-text-muted: #4b6475;
  --app-border: #cdeee8;
  --app-error: #dc2626;
  --app-shadow: 0 10px 28px rgba(15, 118, 110, 0.10);
}

/* 整体背景：浅色渐变叠加天蓝、珊瑚橙与明黄柔和光斑 */
.stApp {
  color: var(--app-text);
  background:
    radial-gradient(circle at 8% 6%, rgba(56, 189, 248, 0.18), transparent 34%),
    radial-gradient(circle at 92% 4%, rgba(255, 122, 89, 0.14), transparent 30%),
    radial-gradient(circle at 50% 100%, rgba(250, 204, 21, 0.12), transparent 38%),
    var(--app-bg);
}
.block-container {
  max-width: 1080px;
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}

/* 标题与说明：渐变文字保证对比度，副标题使用柔和蓝灰 */
h1 {
  font-weight: 800;
  letter-spacing: -0.02em;
  background: linear-gradient(
    100deg,
    var(--app-primary-strong) 0%,
    var(--app-sky-strong) 52%,
    var(--app-coral-strong) 100%
  );
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
[data-testid="stCaptionContainer"] {
  color: var(--app-text-muted);
}

/* 侧边栏：薄荷绿到天蓝的柔和渐变，与主区域风格统一 */
[data-testid="stSidebar"] {
  background: linear-gradient(
    180deg,
    rgba(204, 251, 241, 0.85) 0%,
    rgba(224, 242, 254, 0.85) 55%,
    rgba(255, 247, 237, 0.92) 100%
  );
  border-right: 1px solid var(--app-border);
}
[data-testid="stSidebar"] h3 {
  color: var(--app-primary-strong);
  font-size: 1rem;
  letter-spacing: 0.02em;
}
[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: center;
}

/* 按钮与弹出入口：统一胶囊圆角、青绿描边及悬停/焦点动效 */
.stButton > button,
.stPopover > button,
[data-testid="stPopover"] > button {
  border-radius: 999px;
  border: 1px solid rgba(13, 148, 136, 0.30);
  background: var(--app-surface);
  color: var(--app-primary-strong);
  font-weight: 600;
  transition: transform 0.18s ease, box-shadow 0.18s ease,
    border-color 0.18s ease, background-color 0.18s ease, color 0.18s ease;
}
.stButton > button:hover,
.stPopover > button:hover,
[data-testid="stPopover"] > button:hover {
  transform: translateY(-1px);
  border-color: var(--app-primary);
  background: var(--app-surface-soft);
  color: var(--app-primary-strong);
  box-shadow: 0 8px 18px rgba(13, 148, 136, 0.18);
}
.stButton > button:active,
.stPopover > button:active {
  transform: translateY(0);
  box-shadow: 0 3px 10px rgba(13, 148, 136, 0.18);
}
.stButton > button:focus-visible,
.stPopover > button:focus-visible,
[data-testid="stPopover"] > button:focus-visible {
  outline: 3px solid rgba(56, 189, 248, 0.55);
  outline-offset: 2px;
}
/* 主按钮（已赞、已收藏等激活态）：青绿到天蓝渐变 + 白色文字 */
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--app-primary-strong), var(--app-sky)) !important;
  border-color: transparent !important;
  color: #ffffff !important;
  box-shadow: 0 8px 20px rgba(14, 165, 233, 0.25);
}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
  background: linear-gradient(135deg, var(--app-primary), #38bdf8) !important;
  color: #ffffff !important;
  box-shadow: 0 10px 24px rgba(14, 165, 233, 0.32);
}

/* 输入框与聊天输入栏：圆角卡片 + 天蓝焦点光环 */
[data-testid="stChatInput"] > div {
  background: var(--app-surface) !important;
  border: 1px solid rgba(13, 148, 136, 0.25) !important;
  border-radius: 1.25rem !important;
  box-shadow: var(--app-shadow);
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stChatInput"] > div:focus-within {
  border-color: var(--app-sky) !important;
  box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.20), var(--app-shadow);
}
[data-testid="stChatInput"] textarea {
  color: var(--app-text) !important;
  background: transparent !important;
}
[data-testid="stChatInput"] textarea::placeholder {
  color: #7b93a3 !important;
}
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
  border-radius: 0.85rem;
  border-color: var(--app-border);
  background: var(--app-surface);
  color: var(--app-text);
}
.stTextInput input:focus,
.stTextArea textarea:focus {
  border-color: var(--app-sky);
  box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.22);
}

/* 聊天消息卡片：默认白色卡片，用户与助手消息使用不同柔和渐变区分 */
[data-testid="stChatMessage"] {
  background: rgba(255, 255, 255, 0.88);
  border: 1px solid var(--app-border);
  border-radius: 1.25rem;
  padding: 1rem 1.15rem;
  box-shadow: 0 8px 22px rgba(15, 118, 110, 0.07);
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stChatMessage"]:hover {
  border-color: rgba(14, 165, 233, 0.35);
  box-shadow: 0 10px 26px rgba(14, 165, 233, 0.11);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: linear-gradient(135deg, rgba(224, 242, 254, 0.92), rgba(255, 247, 237, 0.92));
  border-color: rgba(56, 189, 248, 0.35);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.96), rgba(236, 253, 249, 0.94));
}

/* 提示框、折叠面板、弹出层与代码块：统一圆角、描边与阴影 */
[data-testid="stAlert"] {
  border-radius: 1rem;
  border-width: 1px;
  box-shadow: 0 6px 18px rgba(23, 48, 66, 0.06);
}
[data-testid="stAlertContentError"] {
  color: #b91c1c;
}
[data-testid="stAlertContentWarning"] {
  color: #92400e;
}
[data-testid="stAlertContentInfo"] {
  color: #075985;
}
[data-testid="stAlertContentSuccess"] {
  color: #15803d;
}
[data-testid="stExpander"] {
  border: 1px solid var(--app-border);
  border-radius: 1rem;
  background: rgba(255, 255, 255, 0.86);
  overflow: hidden;
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stExpander"]:hover {
  border-color: rgba(14, 165, 233, 0.38);
  box-shadow: 0 8px 20px rgba(14, 165, 233, 0.10);
}
[data-testid="stExpander"] summary:hover {
  background: rgba(204, 251, 241, 0.45);
}
[data-testid="stPopoverBody"] {
  border-radius: 1rem;
  border: 1px solid var(--app-border);
  background: var(--app-surface);
  box-shadow: var(--app-shadow);
}
[data-testid="stCodeBlock"] pre {
  border-radius: 0.9rem;
  border: 1px solid rgba(13, 148, 136, 0.16);
  background: #f0fdfa !important;
}

/* 标签页与单选框：选中、悬停状态使用青绿高亮 */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.4rem;
  border-bottom: 1px solid var(--app-border);
}
.stTabs [data-baseweb="tab"] {
  border-radius: 999px 999px 0 0;
  padding: 0.35rem 1rem;
  color: var(--app-text-muted);
}
.stTabs [data-baseweb="tab"]:hover {
  color: var(--app-primary-strong);
  background: rgba(204, 251, 241, 0.45);
}
.stTabs [aria-selected="true"] {
  color: var(--app-primary-strong) !important;
  background: var(--app-primary-soft);
  font-weight: 700;
}
.stRadio [role="radiogroup"] label {
  border-radius: 0.75rem;
  padding: 0.2rem 0.45rem;
  transition: background-color 0.18s ease, color 0.18s ease;
}
.stRadio [role="radiogroup"] label:hover {
  background: rgba(204, 251, 241, 0.55);
  color: var(--app-primary-strong);
}
a,
a:visited {
  color: var(--app-sky-strong);
}
a:hover {
  color: var(--app-primary-strong);
}

/* 滚动条与窄屏响应式调整 */
::-webkit-scrollbar {
  width: 8px;
  height: 8px;
}
::-webkit-scrollbar-thumb {
  background: rgba(13, 148, 136, 0.28);
  border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
  background: rgba(13, 148, 136, 0.45);
}
@media (max-width: 768px) {
  .block-container {
    padding: 1.1rem 0.8rem 2.4rem;
  }
  h1 {
    font-size: 1.9rem !important;
  }
  [data-testid="stChatMessage"] {
    padding: 0.85rem 0.9rem;
    border-radius: 1rem;
  }
}
@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
</style>"""


def inject_theme_styles() -> None:
    """注入全局主题样式，统一按钮、输入框、卡片、提示框与交互状态。"""
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def _localize_error_detail(detail: str) -> str:
    """将后端常见英文错误信息映射为简体中文，未知内容原样返回。"""
    # 去除首尾空白后先做精确匹配，覆盖固定文案的常见错误。
    normalized = str(detail).strip()
    translated = _API_DETAIL_TRANSLATIONS.get(normalized)
    if translated:
        return translated
    # 再按正则匹配带数字/变量名的动态提示，whole match 避免部分误判。
    for pattern, template in _API_DETAIL_PATTERNS:
        match = pattern.fullmatch(normalized)
        if match:
            return template.format(*match.groups())
    # 无法识别的后端错误保持原文透传，方便定位未覆盖的异常场景。
    return normalized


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
        # 后端 detail 优先翻译为中文展示；无 detail 时回退到底层异常文本。
        detail_text = _localize_error_detail(detail) if detail else None
        st.error(f"{CONNECT_ERROR_PREFIX}{detail_text or exc}")
        return None
    except requests.exceptions.RequestException as exc:
        # 覆盖连接失败、读写超时、DNS 错误等网络层异常。
        st.error(f"{CONNECT_ERROR_PREFIX}{exc}")
        return None
    except ValueError as exc:
        # response.json() 在响应体不是合法 JSON 时抛出 ValueError。
        st.error(f"{INVALID_JSON_PREFIX}{exc}")
        return None
    if not isinstance(payload, dict):
        # 接口契约要求返回 JSON 对象；数组/标量等异常负载直接拒绝。
        st.error(INVALID_PAYLOAD_TEXT)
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
    """从 API 错误响应体中提取可读的简体中文错误提示。"""
    # 无法解析出 detail 时使用固定兜底文案，避免向用户展示原始 JSON/异常堆栈。
    detail = _detail_from_payload(payload)
    return _localize_error_detail(detail) if detail else DEFAULT_ERROR_DETAIL


def main() -> None:
    """渲染多会话 Streamlit 应用界面。"""
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    # 注入统一主题样式，保证原生组件与自定义回答操作栏配色一致。
    inject_theme_styles()
    # 页面主标题与副标题说明：均来自中文常量，便于统一维护与测试断言。
    st.title(PAGE_TITLE)
    st.caption(PAGE_DESCRIPTION)

    # 若通过分享链接（?share=...）打开，在页面顶部只读展示分享的回答；
    # 普通访问（无 share 参数）时该函数直接返回，不产生任何界面元素。
    render_shared_answer(st.query_params.get("share"))

    # 初始化聊天历史结构：每个会话包含标题与消息列表，
    # 使用整数 chat_id 作为稳定 key，避免切换/新建时控件状态错位。
    if "chats" not in st.session_state:
        st.session_state.chats = {
            1: {"title": NEW_CHAT_TITLE, "messages": []}
        }

    # 记录当前激活会话 ID
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = 1

    # 记录下一个待分配的会话 ID
    if "next_chat_id" not in st.session_state:
        st.session_state.next_chat_id = 2

    # 侧边栏导航：新建对话、清空当前对话以及对话切换列表。
    with st.sidebar:
        # 新建对话按钮
        if st.button(
            "新建对话",
            key="new_chat_btn",
            icon=":material/add_comment:",
            width="stretch",
        ):
            new_id = st.session_state.next_chat_id
            timestamp = datetime.datetime.now().strftime("%H:%M")
            st.session_state.chats[new_id] = {
                "title": f"对话 {new_id}（{timestamp}）",
                "messages": [],
            }
            st.session_state.active_chat_id = new_id
            st.session_state.next_chat_id += 1
            st.rerun()

        # 清空当前对话按钮
        if st.button(
            "清空当前对话",
            key="clear_chat_btn",
            icon=":material/delete_sweep:",
            width="stretch",
        ):
            st.session_state.chats[st.session_state.active_chat_id]["messages"] = []
            st.rerun()

        # 展示可切换的对话列表
        st.write("### 我的对话")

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
            "选择对话：",
            options=chat_ids,
            format_func=lambda x: chat_options[x],
            label_visibility="collapsed",
            index=chat_ids.index(active_chat_key),
        )

        # 用户切换会话时更新激活会话 ID
        if int(selected_chat) != st.session_state.active_chat_id:
            st.session_state.active_chat_id = int(selected_chat)
            st.rerun()

        # 侧边栏收藏夹：查看已收藏回答内容并支持取消收藏。
        render_favorites_sidebar()

    # 获取当前会话数据
    current_chat = st.session_state.chats[st.session_state.active_chat_id]
    current_messages = current_chat["messages"]

    # 聊天输入框（Streamlit 会自动将其固定在页面底部）
    prompt = st.chat_input(CHAT_INPUT_PLACEHOLDER)

    # 空状态提示：仅在当前会话尚无消息且本次未输入问题时展示。
    if not current_messages and not prompt:
        st.info(EMPTY_CHAT_HINT)

    # 展示当前会话的全部消息；仅助手回答下方渲染操作功能模块。
    for message_index, message in enumerate(current_messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("role") == "assistant":
                render_message_actions(
                    chat_id=st.session_state.active_chat_id,
                    message_index=message_index,
                    chat_title=current_chat.get("title", DEFAULT_CHAT_TITLE),
                    content=message.get("content", ""),
                )

    if prompt:
        # 将用户消息写入聊天历史
        current_messages.append({"role": "user", "content": prompt})

        # 展示用户消息
        with st.chat_message("user"):
            st.markdown(prompt)

        # 处理助手响应
        with st.chat_message("assistant"):
            with st.spinner(SPINNER_TEXT):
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
                        # 新生成的助手回答同样在末尾渲染操作功能模块，
                        # 消息下标取追加后的最后一条，保证与历史重绘时 key 一致。
                        render_message_actions(
                            chat_id=st.session_state.active_chat_id,
                            message_index=len(current_messages) - 1,
                            chat_title=current_chat.get("title", DEFAULT_CHAT_TITLE),
                            content=full_response,
                        )
                    else:
                        # 响应 200 但缺少 ai 消息时展示可读 detail 或兜底提示。
                        st.error(error_detail(response))

    # 页面底部统一品牌与宣传语，呼应全站青春活力主题。
    st.caption(FOOTER_CAPTION)


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    main()
