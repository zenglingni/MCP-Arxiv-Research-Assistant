"""助手回答操作模块：复制、点赞、分享到微信与收藏。

本模块将聊天界面中「助手回答下方操作栏」的全部逻辑从 ``streamlit_app``
中拆出，保持界面主流程清晰：

* 纯函数层：消息键生成、点赞/收藏状态读写、分享文案与链接编解码、
  复制按钮 HTML/JS 生成，均可在不启动 Streamlit 的情况下单独单测；
* 界面渲染层：``render_message_actions`` 渲染紧凑操作栏，
  ``render_favorites_sidebar`` 渲染侧边栏收藏夹，
  ``render_shared_answer`` 渲染通过分享链接打开的只读回答。

异常处理约定：
* 剪贴板写入失败时前端脚本自动回退到 ``document.execCommand("copy")``，
  仍失败则在按钮旁给出「复制失败，请手动复制」提示；
* 分享文案/链接生成或解析失败抛出 :class:`ShareLinkError`，界面展示可读提示；
* 点赞/收藏状态异常由界面层捕获并展示对用户友好的错误提示，不让页面崩溃。
"""

from __future__ import annotations

import base64
import binascii
import datetime
import hashlib
import json
from typing import Any, Mapping, MutableMapping
from urllib.parse import urlsplit

import streamlit as st

from app_config import get_env_str

# 会话状态键：点赞状态与收藏列表均独立于聊天历史存储，
# 不修改原有 messages 结构，避免影响多轮对话与历史记录逻辑。
LIKES_STATE_KEY = "message_likes"
FAVORITES_STATE_KEY = "favorite_messages"

# 分享链接相关配置：默认指向本地 Streamlit 地址，可通过环境变量覆盖。
SHARE_BASE_URL_ENV = "STREAMLIT_SHARE_BASE_URL"
DEFAULT_SHARE_BASE_URL = "http://localhost:8501"
# 分享链接最大长度：超过后浏览器/聊天工具可能截断，改为提示用户发送分享文案
MAX_SHARE_LINK_LENGTH = 8000
# 解码令牌最大长度：防止恶意构造超长 base64 文本拖慢解析
MAX_SHARE_TOKEN_LENGTH = 10000
SHARE_TEXT_HEADER = "【arXiv 研究助手 · 研究回答】"
# 会话标题缺省时的中文兜底标题，保证收藏夹等位置不出现英文。
DEFAULT_CHAT_TITLE = "对话"

# 复制按钮文案常量，前端脚本与测试共用。
COPY_BUTTON_LABEL = "复制"
COPY_SUCCESS_TEXT = "已复制"
COPY_FAILURE_TEXT = "复制失败，请手动复制"

# 用户可见的异常提示文案。
LIKE_SAVE_ERROR_TEXT = "点赞状态保存失败，请稍后重试。"
FAVORITE_SAVE_ERROR_TEXT = "收藏失败，请稍后重试。"
UNFAVORITE_ERROR_TEXT = "取消收藏失败，请稍后重试。"
FAVORITE_MISSING_TEXT = "该收藏已不存在，可能已被移除。"


class ShareLinkError(ValueError):
    """分享文案/链接生成或解析失败时抛出的可读异常。"""


# ---------------------------------------------------------------------------
# 消息键与状态读写
# ---------------------------------------------------------------------------
def build_message_key(chat_id: int, message_index: int, content: str) -> str:
    """为某条助手回答生成稳定且可安全用作控件 key 的标识。

    键由会话 ID、消息下标与回答内容摘要组成：同一会话中内容相同但位置
    不同的回答互不干扰；清空会话后新回答即使碰巧落在相同下标，内容摘要
    不同也不会误继承旧的点赞/收藏状态。仅使用字母、数字与连字符，避免
    特殊字符影响 Streamlit 控件 key 与前端 DOM id。
    """
    digest = hashlib.sha1(str(content).encode("utf-8")).hexdigest()[:12]
    return f"{chat_id}-{message_index}-{digest}"


def is_liked(state: Mapping[str, Any], message_key: str) -> bool:
    """读取某条回答的点赞状态；状态缺失或结构损坏时安全回退为未点赞。"""
    likes = state.get(LIKES_STATE_KEY)
    # 会话状态可能因旧版本或外部写入而缺失/损坏，非字典一律视为未点赞。
    if not isinstance(likes, dict):
        return False
    # 仅当键存在且值为真时视为已点赞，未出现的消息默认未赞。
    return bool(likes.get(message_key, False))


def toggle_like(state: MutableMapping[str, Any], message_key: str) -> bool:
    """切换某条回答的点赞/取消点赞状态，返回切换后的状态。

    以拷贝方式更新字典再写回会话状态，避免直接修改原对象造成状态不一致；
    若已有状态不是字典（如被外部写坏），自动重置为空字典后继续执行。
    """
    raw_likes = state.get(LIKES_STATE_KEY)
    # 先浅拷贝一份再写回：即便原状态字典来自外部引用，也不会原地被修改。
    likes = dict(raw_likes) if isinstance(raw_likes, dict) else {}
    # 取反当前状态：True -> 取消点赞，False -> 点赞。
    new_value = not bool(likes.get(message_key, False))
    if new_value:
        likes[message_key] = True
    else:
        # 取消点赞时移除键，保持会话状态简洁。
        likes.pop(message_key, None)
    state[LIKES_STATE_KEY] = likes
    return new_value


def get_favorites(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """返回当前收藏列表的合法条目；状态缺失或损坏时返回空列表。"""
    raw_favorites = state.get(FAVORITES_STATE_KEY)
    # 非列表结构（缺失、被写成字符串等）直接视为没有收藏。
    if not isinstance(raw_favorites, list):
        return []
    # 只保留“字典且 message_key 为字符串”的条目，过滤历史遗留的脏数据。
    return [
        item
        for item in raw_favorites
        if isinstance(item, dict) and isinstance(item.get("message_key"), str)
    ]


def is_favorited(state: Mapping[str, Any], message_key: str) -> bool:
    """判断某条回答是否已收藏。"""
    # 收藏列表按 message_key 唯一标识同一条回答，命中任意一项即已收藏。
    return any(
        item.get("message_key") == message_key for item in get_favorites(state)
    )


def toggle_favorite(
    state: MutableMapping[str, Any],
    *,
    message_key: str,
    chat_id: int,
    chat_title: str,
    content: str,
    saved_at: str | None = None,
) -> bool:
    """切换收藏状态：未收藏则加入收藏列表，已收藏则移除。

    返回切换后的状态（``True`` 表示已收藏，``False`` 表示已取消收藏）。
    收藏时保存回答内容与来源会话的快照，因此即使原会话被清空或切换，
    收藏夹中仍可查看完整回答。内容为空或消息键非法时抛出 ``ValueError``。
    """
    # 校验消息键与回答内容：无法定位或空内容不具备收藏价值，直接抛出可读异常。
    if not isinstance(message_key, str) or not message_key:
        raise ValueError("回答标识无效，无法收藏。")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("当前回答内容为空，无法收藏。")

    # 复制列表后操作，避免直接修改会话状态中的原始列表对象。
    favorites = [dict(item) for item in get_favorites(state)]
    # 若已存在同标识收藏，本次点击视为取消收藏并从列表移除。
    for index, item in enumerate(favorites):
        if item.get("message_key") == message_key:
            favorites.pop(index)
            state[FAVORITES_STATE_KEY] = favorites
            return False

    # 首次收藏：保存回答内容与来源会话快照，空标题统一回退中文默认标题。
    favorites.append(
        {
            "message_key": message_key,
            "chat_id": chat_id,
            "chat_title": str(chat_title or DEFAULT_CHAT_TITLE),
            "content": content,
            # 未显式传入保存时间时记录当前分钟级时间，便于收藏夹展示。
            "saved_at": saved_at
            or datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    )
    state[FAVORITES_STATE_KEY] = favorites
    return True


def remove_favorite(state: MutableMapping[str, Any], message_key: str) -> bool:
    """按消息键移除收藏，返回是否实际移除了条目。"""
    favorites = [dict(item) for item in get_favorites(state)]
    # 过滤掉目标消息键对应的条目，保留其余收藏的顺序不变。
    remaining = [
        item for item in favorites if item.get("message_key") != message_key
    ]
    # 长度未变化说明目标收藏本就不存在，不写回状态并返回 False。
    if len(remaining) == len(favorites):
        return False
    state[FAVORITES_STATE_KEY] = remaining
    return True


# ---------------------------------------------------------------------------
# 分享文案与链接
# ---------------------------------------------------------------------------
def build_share_text(content: str) -> str:
    """生成适合粘贴到微信聊天的分享文案。"""
    # 空回答或非法类型无法分享，抛出可读异常由界面层展示警告。
    if not isinstance(content, str) or not content.strip():
        raise ShareLinkError("当前回答内容为空，无法生成分享文案。")
    # 标题与正文之间空两行，保证粘贴到聊天窗口后层级清晰。
    return f"{SHARE_TEXT_HEADER}\n\n{content}"


def encode_share_content(content: str) -> str:
    """将回答内容编码为 URL 安全的 Base64 文本（去掉填充等号）。"""
    if not isinstance(content, str) or not content.strip():
        raise ShareLinkError("当前回答内容为空，无法生成分享链接。")
    # 使用 urlsafe Base64 将 +/ 替换为 -_，避免查询参数中需要额外转义。
    encoded = base64.urlsafe_b64encode(content.encode("utf-8")).decode("ascii")
    # 去掉末尾填充等号，缩短链接长度并避免等号在 URL 中的歧义。
    return encoded.rstrip("=")


def decode_share_content(token: str) -> str:
    """解码分享链接中的回答内容，非法/损坏/过长令牌抛出可读异常。"""
    # 先拦截空值/非字符串，再去除首尾空白（URL 查询参数可能带多余空格）。
    if not isinstance(token, str) or not token.strip():
        raise ShareLinkError("分享链接缺少有效内容。")
    cleaned = token.strip()
    # 超长令牌会拖慢解码且几乎不可能是正常生成的分享链接，直接拒绝。
    if len(cleaned) > MAX_SHARE_TOKEN_LENGTH:
        raise ShareLinkError("分享链接内容过长或已损坏，无法加载。")
    try:
        # 先按 URL 安全字符严格校验，再补齐 Base64 填充并解码。
        padded = cleaned + "=" * (-len(cleaned) % 4)
        raw = base64.b64decode(
            padded.encode("ascii"), altchars=b"-_", validate=True
        )
        content = raw.decode("utf-8")
    except (UnicodeError, ValueError, binascii.Error) as exc:
        # 非法字符、错误填充或非 UTF-8 字节统一转换为可读的分享异常。
        raise ShareLinkError("分享链接无效或已损坏，无法加载分享内容。") from exc
    # 解码后仅剩空白同样视为无效分享内容。
    if not content.strip():
        raise ShareLinkError("分享链接缺少有效内容。")
    return content


def _resolve_share_base_url(base_url: str | None) -> str:
    """解析并校验分享链接的基础地址，非法配置抛出 :class:`ShareLinkError`。"""
    # 优先使用显式传入的地址，否则读取环境变量，未设置时回退本地默认地址。
    raw = (
        base_url
        if base_url is not None
        else get_env_str(SHARE_BASE_URL_ENV, DEFAULT_SHARE_BASE_URL)
    )
    candidate = str(raw).strip()
    # 空白地址（例如环境变量被清空）同样回退默认值，避免生成无效链接。
    if not candidate:
        candidate = DEFAULT_SHARE_BASE_URL
    parsed = urlsplit(candidate)
    # 仅允许 http/https 且必须包含主机名，防止生成 file:// 等异常链接。
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ShareLinkError(
            f"分享链接基础地址配置无效，请检查 {SHARE_BASE_URL_ENV}。"
        )
    # 后续会拼接 ?share=...，基础地址本身不允许再带查询参数或锚点。
    if parsed.query or parsed.fragment:
        raise ShareLinkError(
            f"分享链接基础地址不能包含查询参数或锚点，请检查 {SHARE_BASE_URL_ENV}。"
        )
    # 去除末尾多余斜杠，保证后续拼接 /?share= 时不会出现双斜杠。
    return candidate.rstrip("/")


def build_share_link(
    content: str,
    *,
    base_url: str | None = None,
    max_length: int = MAX_SHARE_LINK_LENGTH,
) -> str:
    """生成可在浏览器中打开并还原回答内容的分享链接。

    链接格式为 ``{base_url}/?share={token}``；当生成结果超过 ``max_length``
    时抛出 :class:`ShareLinkError`，由界面提示用户改用分享文案。
    """
    # 先编码回答正文，再校验基础地址，保证空内容与错误配置都能尽早暴露。
    token = encode_share_content(content)
    resolved_base = _resolve_share_base_url(base_url)
    link = f"{resolved_base}/?share={token}"
    # 超长链接在聊天工具中容易被截断，改为引导用户分享纯文本文案。
    if len(link) > max_length:
        raise ShareLinkError(
            "当前回答较长，无法生成完整的分享链接，请改用分享文案发送到微信。"
        )
    return link


# ---------------------------------------------------------------------------
# 复制按钮（HTML + 前端剪贴板脚本）
# ---------------------------------------------------------------------------
_COPY_BUTTON_TEMPLATE = """<div class="ma-copy-wrap">
  <button type="button" id="%%BUTTON_ID%%" class="ma-copy-btn" aria-label="%%ARIA_LABEL%%">
    <!-- 装饰性复制图标：仅作视觉提示，对读屏器隐藏 -->
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"></path>
    </svg>
    <span>%%BUTTON_LABEL%%</span>
  </button>
  <span id="%%STATUS_ID%%" class="ma-copy-status" role="status" aria-live="polite"></span>
</div>
<style>
.ma-copy-wrap {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
  font-family: inherit;
}
/* 复制按钮与全局主题保持一致：胶囊圆角、青绿描边，悬停/焦点使用青绿与天蓝高亮 */
.ma-copy-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.35rem;
  min-height: 2.25rem;
  padding: 0.35rem 0.9rem;
  font-family: inherit;
  font-size: 0.875rem;
  font-weight: 600;
  line-height: 1.6;
  color: var(--app-primary-strong, #0f766e);
  background: var(--app-surface, #ffffff);
  border: 1px solid rgba(13, 148, 136, 0.3);
  border-radius: 999px;
  cursor: pointer;
  white-space: nowrap;
  transition: transform 0.18s ease, box-shadow 0.18s ease,
    border-color 0.18s ease, background-color 0.18s ease, color 0.18s ease;
}
.ma-copy-btn:hover {
  transform: translateY(-1px);
  border-color: var(--app-primary, #0d9488);
  color: var(--app-primary-strong, #0f766e);
  background: var(--app-surface-soft, #ecfdf9);
  box-shadow: 0 8px 18px rgba(13, 148, 136, 0.18);
}
.ma-copy-btn:active {
  transform: translateY(0);
  box-shadow: 0 3px 10px rgba(13, 148, 136, 0.18);
}
.ma-copy-btn:focus-visible {
  outline: 3px solid rgba(56, 189, 248, 0.55);
  outline-offset: 2px;
}
.ma-copy-btn svg {
  width: 1rem;
  height: 1rem;
  flex-shrink: 0;
}
.ma-copy-status {
  font-size: 0.8rem;
  font-weight: 600;
  line-height: 1.4;
  color: var(--app-primary-strong, #0f766e);
  white-space: nowrap;
}
.ma-copy-status.ma-copy-error {
  color: var(--app-error, #dc2626);
}
</style>
<script>
(function () {
  var button = document.getElementById("%%BUTTON_ID%%");
  var status = document.getElementById("%%STATUS_ID%%");
  if (!button || !status) { return; }
  var answerText = %%CONTENT_JSON%%;
  var resetTimer = null;

  // 写入状态提示并按是否错误切换颜色，2.5 秒后自动清空
  function setStatus(message, isError) {
    status.textContent = message;
    status.classList.toggle("ma-copy-error", Boolean(isError));
    if (resetTimer) { window.clearTimeout(resetTimer); }
    resetTimer = window.setTimeout(function () {
      status.textContent = "";
      status.classList.remove("ma-copy-error");
    }, 2500);
  }

  // 降级复制方案：在非安全上下文或剪贴板 API 失败时选中临时文本框后执行 execCommand
  function fallbackCopy(text) {
    var area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.top = "0";
    area.style.left = "0";
    area.style.width = "1px";
    area.style.height = "1px";
    area.style.opacity = "0";
    document.body.appendChild(area);
    try {
      area.focus();
      area.select();
      area.setSelectionRange(0, area.value.length);
      return document.execCommand("copy");
    } catch (error) {
      return false;
    } finally {
      document.body.removeChild(area);
    }
  }

  // 点击处理：优先异步剪贴板 API，失败或不可用时依次回退到 execCommand
  button.addEventListener("click", function () {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(answerText).then(function () {
        setStatus("%%SUCCESS_TEXT%%", false);
      }).catch(function () {
        if (fallbackCopy(answerText)) {
          setStatus("%%SUCCESS_TEXT%%", false);
        } else {
          setStatus("%%FAILURE_TEXT%%", true);
        }
      });
    } else if (fallbackCopy(answerText)) {
      setStatus("%%SUCCESS_TEXT%%", false);
    } else {
      setStatus("%%FAILURE_TEXT%%", true);
    }
  });
})();
</script>"""


def build_copy_button_html(message_key: str, content: str) -> str:
    """生成「复制」按钮的 HTML/CSS/JS 片段。

    * DOM id 由消息键摘要生成，保证同一页面多条回答互不冲突；
    * 回答文本通过 ``json.dumps`` 序列化并转义 ``<``/``>``/``&``，
      避免内容中的 ``</script>`` 等字符破坏脚本或造成注入；
    * 优先使用异步剪贴板 API，失败时回退到临时 ``textarea`` + ``execCommand``，
      两者都失败时在按钮旁展示可读错误提示。
    """
    # 用消息键的 SHA-256 前 16 位构造 DOM id，既保证长度固定又避免特殊字符。
    digest = hashlib.sha256(str(message_key).encode("utf-8")).hexdigest()[:16]
    button_id = f"ma-copy-btn-{digest}"
    status_id = f"ma-copy-status-{digest}"
    # 转义 HTML 脚本敏感字符，确保任意 Markdown/代码内容都可安全嵌入脚本。
    content_json = (
        json.dumps(str(content), ensure_ascii=False)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    html = _COPY_BUTTON_TEMPLATE
    # 先替换固定占位符，最后插入用户内容，避免内容中恰好出现占位符被二次替换。
    replacements = {
        "%%BUTTON_ID%%": button_id,
        "%%STATUS_ID%%": status_id,
        "%%ARIA_LABEL%%": f"{COPY_BUTTON_LABEL}当前回答",
        "%%BUTTON_LABEL%%": COPY_BUTTON_LABEL,
        "%%SUCCESS_TEXT%%": COPY_SUCCESS_TEXT,
        "%%FAILURE_TEXT%%": COPY_FAILURE_TEXT,
        "%%CONTENT_JSON%%": content_json,
    }
    # 将 CONTENT_JSON 放最后替换，保证内容中的占位符文本不被误处理。
    for placeholder in (
        "%%BUTTON_ID%%",
        "%%STATUS_ID%%",
        "%%ARIA_LABEL%%",
        "%%BUTTON_LABEL%%",
        "%%SUCCESS_TEXT%%",
        "%%FAILURE_TEXT%%",
        "%%CONTENT_JSON%%",
    ):
        html = html.replace(placeholder, replacements[placeholder])
    return html


# ---------------------------------------------------------------------------
# 界面渲染层
# ---------------------------------------------------------------------------
def _render_like_button(message_key: str) -> None:
    """渲染点赞/取消点赞切换按钮并记录状态。"""
    # 根据已有状态决定文案、图标样式与悬浮提示，已赞时使用主按钮高亮。
    liked = is_liked(st.session_state, message_key)
    clicked = st.button(
        "已赞" if liked else "点赞",
        key=f"like_{message_key}",
        icon=":material/thumb_up:",
        type="primary" if liked else "secondary",
        help="点击取消点赞" if liked else "觉得这条回答有帮助",
    )
    # 未点击时仅完成渲染，不触碰会话状态。
    if not clicked:
        return
    try:
        toggle_like(st.session_state, message_key)
    except Exception:
        # 会话状态写入异常时展示友好提示，不影响其余回答与操作栏渲染。
        st.error(LIKE_SAVE_ERROR_TEXT)
    else:
        # 状态写入成功后立即重跑，让按钮文案与样式同步到最新状态。
        st.rerun()


def _render_share_popover(message_key: str, content: str) -> None:
    """渲染「分享到微信」入口：展示可复制的分享文案与可分享链接。"""
    # 每个回答使用独立的 popover key，避免多条回答的弹出层状态互相影响。
    with st.popover(
        "分享到微信",
        key=f"share_{message_key}",
        icon=":material/share:",
    ):
        # 分享文案：任何长度都能生成，适合直接粘贴到微信聊天。
        st.write("微信分享文案")
        try:
            share_text = build_share_text(content)
        except ShareLinkError as exc:
            st.warning(str(exc))
        else:
            # st.code 自带一键复制按钮，复制失败由 Streamlit 内置逻辑兜底提示。
            st.code(share_text, language=None)

        # 分享链接：回答过长或基础地址非法时仅展示友好警告，不影响分享文案。
        st.write("分享链接")
        try:
            share_link = build_share_link(content)
        except ShareLinkError as exc:
            st.warning(str(exc))
        else:
            st.code(share_link, language=None)
            st.write("复制分享文案或链接后，粘贴到微信聊天中即可分享。")


def _render_favorite_button(
    *,
    message_key: str,
    chat_id: int,
    chat_title: str,
    content: str,
) -> None:
    """渲染收藏/已收藏切换按钮并更新收藏列表。"""
    # 根据收藏状态切换文案、实心/空心书签图标与主/次按钮样式。
    favorited = is_favorited(st.session_state, message_key)
    clicked = st.button(
        "已收藏" if favorited else "收藏",
        key=f"favorite_{message_key}",
        icon=":material/bookmark:" if favorited else ":material/bookmark_border:",
        type="primary" if favorited else "secondary",
        help="点击取消收藏" if favorited else "将这条回答加入收藏",
    )
    if not clicked:
        return
    try:
        # 收藏时一并传入会话标题与回答正文，生成可独立查看的内容快照。
        toggle_favorite(
            st.session_state,
            message_key=message_key,
            chat_id=chat_id,
            chat_title=chat_title,
            content=content,
        )
    except Exception:
        # 写入失败（如内容为空/状态异常）展示友好错误而不让整页崩溃。
        st.error(FAVORITE_SAVE_ERROR_TEXT)
    else:
        # 成功后重跑，使按钮与侧边栏收藏夹立即反映最新状态。
        st.rerun()


def render_message_actions(
    *,
    chat_id: int,
    message_index: int,
    chat_title: str,
    content: str,
) -> None:
    """在一条助手回答下方渲染紧凑的四个操作按钮。

    仅在助手消息后调用；用户消息不会渲染本操作栏。操作栏使用横向容器
    将复制、点赞、分享到微信、收藏四个入口紧凑排列，按钮与复制片段
    统一使用青春活力主题的胶囊圆角与青绿/天蓝交互配色。
    """
    message_key = build_message_key(chat_id, message_index, content)
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        # 复制按钮需要浏览器剪贴板权限，使用带 JS 的 st.html（非 iframe）实现一键复制。
        st.html(
            build_copy_button_html(message_key, content),
            width="content",
            unsafe_allow_javascript=True,
        )
        _render_like_button(message_key)
        _render_share_popover(message_key, content)
        _render_favorite_button(
            message_key=message_key,
            chat_id=chat_id,
            chat_title=chat_title,
            content=content,
        )


def _favorite_preview(content: str, limit: int = 24) -> str:
    """提取收藏内容的单行预览，作为侧边栏折叠项标题。"""
    # 将换行、制表符等连续空白折叠为单个空格，保证折叠项标题不撑高。
    single_line = " ".join(str(content).split())
    # 未超长时原样返回；超长时截断并追加省略号提示仍有更多内容。
    if len(single_line) <= limit:
        return single_line
    return single_line[:limit] + "…"


def render_favorites_sidebar() -> None:
    """在侧边栏渲染收藏夹列表，支持展开查看完整收藏内容与取消收藏。"""
    favorites = get_favorites(st.session_state)
    # 标题实时展示收藏数量，方便用户确认收藏操作是否生效。
    st.write(f"### 收藏夹（{len(favorites)}）")
    # 空状态：没有收藏时只展示提示文案，不渲染任何折叠项。
    if not favorites:
        st.write("暂无收藏内容")
        return

    for favorite in favorites:
        # 逐项做缺省回退：历史收藏可能缺少标题/时间字段，避免界面报错。
        message_key = str(favorite["message_key"])
        chat_title = str(favorite.get("chat_title") or DEFAULT_CHAT_TITLE)
        saved_at = str(favorite.get("saved_at") or "")
        content = str(favorite.get("content") or "")
        # 折叠项标题使用单行摘要，空内容显示占位文案；有保存时间则追加显示。
        preview = _favorite_preview(content) or "（空内容）"
        label = f"{preview} · {saved_at}" if saved_at else preview
        with st.expander(label):
            # 展开后展示完整回答与来源会话，每个条目拥有独立的取消收藏按钮 key。
            st.markdown(content)
            st.write(f"来源：{chat_title}")
            if st.button("取消收藏", key=f"remove_favorite_{message_key}"):
                try:
                    removed = remove_favorite(st.session_state, message_key)
                except Exception:
                    # 会话状态写入异常时给出友好错误提示。
                    st.error(UNFAVORITE_ERROR_TEXT)
                else:
                    if removed:
                        # 实际移除成功后重跑刷新收藏夹列表。
                        st.rerun()
                    else:
                        # 收藏已不存在（可能已被其他操作移除），提示并保留页面状态。
                        st.warning(FAVORITE_MISSING_TEXT)


def render_shared_answer(token: Any) -> None:
    """渲染通过 ``?share=<token>`` 打开的回答内容。

    无分享参数时直接返回；令牌非法、损坏或过长时展示友好提示而不抛出异常。
    分享内容以只读方式渲染在展开容器中，不写入当前聊天历史。
    """
    # 重复查询参数在 Streamlit 中可能以列表形式传入，统一取第一个值。
    if isinstance(token, (list, tuple)):
        token = token[0] if token else None
    # 普通访问（无 share 参数）直接返回，不产生任何界面元素。
    if token is None:
        return
    # 空令牌或非字符串参数属于无效分享链接，给出友好提示。
    if not isinstance(token, str) or not token.strip():
        st.warning("分享链接无效或已损坏，无法加载分享内容。")
        return
    try:
        content = decode_share_content(token)
    except ShareLinkError as exc:
        # 解码失败时拼出具体原因（空内容/超长/损坏），便于用户排查链接是否完整。
        st.warning(f"无法打开分享内容：{exc}")
        return
    # 只读展开容器默认展开，直接呈现好友分享的完整回答，不写入聊天历史。
    with st.expander("来自好友分享的研究回答", expanded=True):
        st.markdown(content)
