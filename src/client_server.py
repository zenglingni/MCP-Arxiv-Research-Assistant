"""MCP 研究助手的 FastAPI 协调服务。

对外提供 HTTP API（``POST /research``），通过 LangGraph ReAct Agent
协调 arXiv 与 DocLing 两个 MCP 服务完成研究问答；
同时提供 ``GET /health`` 存活探针供 Docker Compose / 编排系统使用。

HTTP 接口契约：
* ``GET /health``：返回 ``{"status": "ok"}``；
* ``POST /research``：接收 ``{"prompt": "..."}``，返回
  ``{"messages": [{"human": "..."}, {"ai": "..."}]}``；
* 错误映射：请求校验失败返回 422（Pydantic 或 ``ValueError``）、
  缺少必需配置返回 503、Agent/上游异常或整体超时返回脱敏的 502。

防链接编造设计：
* ``AGENT_SYSTEM_PROMPT`` 通过 ``create_react_agent(..., state_modifier=...)``
  注入系统提示，强制模型在涉及论文/链接的追问时重新调用 ``search_arxiv``，
  且只能原样引用工具返回的 ``Abs Url`` / ``PDF Url``，禁止输出
  ``2507.xxxxx`` 等占位 arXiv 编号；
* ``arxiv_server`` 工具输出同时包含真实摘要页链接与 PDF 链接，为提示词约束
  提供可信数据源。

可测试性设计：
* 对话模型采用懒加载（:func:`get_model`），导入本模块时不要求已配置
  ``DEEPSEEK_API_KEY`` / ``DEEPSEEK_BASE_URL`` / ``DEEPSEEK_MODEL``。
* 模型接入 DeepSeek 的 OpenAI 兼容接口：通过 ``ChatOpenAI`` 指定
  ``base_url=https://api.deepseek.com`` 与 ``model=deepseek-chat``。
* MCP 服务地址由环境变量驱动（本地默认 localhost，Docker Compose 内
  注入服务名），不再写死在代码里。
* :func:`process_prompt` 接受可选的关键字参数工厂，测试无需篡改模块全局
  变量即可注入伪实现；生产调用保持原有 ``process_prompt(prompt)`` 签名。
* 通过 ``asyncio.wait_for`` 为单次 ``/research`` 设置整体超时
  （``RESEARCH_TIMEOUT``，默认 120 秒），覆盖 LLM 规划与全部 MCP 工具调用；
  该值小于 Streamlit 的 ``RESEARCH_API_TIMEOUT``（默认 300 秒），确保上游
  异常时前端能收到后端返回的 502 错误，而不是一直等待到自己的读超时。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from contextlib import AbstractAsyncContextManager
from typing import Any, Callable, Dict, Iterable

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field, field_validator

from app_config import ConfigurationError, get_env_float, get_env_int, get_env_str

logger = logging.getLogger(__name__)

# 加载 .env 文件中的环境变量（已存在的环境变量优先）。
load_dotenv()

# 本地开发默认连接本机 MCP SSE 端口；Docker Compose 会通过环境变量
# ARXIV_SERVER_URL / DOCLING_SERVER_URL 注入容器服务名地址。
DEFAULT_ARXIV_SERVER_URL = "http://localhost:8000/sse"
DEFAULT_DOCLING_SERVER_URL = "http://localhost:8001/sse"
# DeepSeek OpenAI 兼容接口的默认地址与默认对话模型（可通过环境变量覆盖）
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
# 单次 /research 的 prompt 上限。Streamlit 多轮对话会把历史展平后发送，
# 8000 字符在多轮长回答后极易触发 422，这里放宽到 32000 字符（仍在
# DeepSeek 上下文窗口内），前端同时会按 MAX_HISTORY_CHARS 裁剪旧历史。
MAX_PROMPT_LENGTH = 32000
# 单次 /research 整体执行上限（秒），覆盖 LLM 规划、MCP 工具调用与内部重试。
# 默认 120 秒：既给正常的多步研究流程留出余量，又必须小于 Streamlit 的
# RESEARCH_API_TIMEOUT（默认 300 秒），确保后端超时返回的 502 能先于前端
# 的 Read timed out 被接收。可通过环境变量 RESEARCH_TIMEOUT 覆盖（>= 1）。
DEFAULT_RESEARCH_TIMEOUT = 120.0
RESEARCH_TIMEOUT = get_env_float(
    "RESEARCH_TIMEOUT", DEFAULT_RESEARCH_TIMEOUT, minimum=1.0
)


# ReAct Agent 的系统提示词：强制模型按需重新检索、只引用工具返回的真实链接，
# 防止多轮追问“没有链接吗”时编造 2507.xxxxx 等无效 arXiv 链接。
# 说明：Streamlit 多轮会话只会把最终回复文本展平后发给后端，工具返回的
# 链接不会保存在 UI 历史中，因此提示词明确要求模型在缺少已验证 URL 时
# 重新调用 search_arxiv，而不是根据记忆拼凑编号。
AGENT_SYSTEM_PROMPT = (
    "You are a research assistant with access to `search_arxiv` and DocLing tools.\n"
    "Strict citation and tool-use rules:\n"
    "1. For any request involving papers, literature, arXiv links, or follow-ups such as "
    "'no links?' / 'where are the links?', you MUST call `search_arxiv` again unless the "
    "exact verified URLs are already present in the conversation context.\n"
    "2. Only cite links that appear verbatim in `search_arxiv` tool output (`Abs Url` or "
    "`PDF Url`). Never invent, guess, or construct arXiv identifiers or URLs, and never "
    "output placeholders such as '2507.xxxxx'.\n"
    "3. If no verified link is available after searching, state that explicitly instead of "
    "fabricating one. Format links as markdown using the real tool URLs, e.g. "
    "[Paper Title](Abs Url).\n"
    "4. Only pass URLs returned by `search_arxiv` to `extract_article_content` or "
    "`get_article_preview`. Reply in the same language as the user."
)


class ResearchRequest(BaseModel):
    """``POST /research`` 的请求体，带严格长度与空白校验。

    ``prompt`` 长度限制为 1..``MAX_PROMPT_LENGTH``（32000）字符；
    超出时由 FastAPI/Pydantic 返回 422 校验错误，前端会展示具体原因。
    """

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PROMPT_LENGTH,
        description="Research question sent to the ReAct agent.",
    )

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        """去除首尾空白并拒绝纯空白 prompt。"""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("`prompt` must not be blank.")
        return cleaned


# FastAPI 应用实例：仅注册 ``/health`` 与 ``/research`` 两个路由，
# 所有业务异常在路由层统一映射为脱敏 HTTP 错误。
app = FastAPI(title="Research Assistant API")


def get_mcp_server_urls() -> dict[str, dict[str, str]]:
    """返回 MCP 服务连接配置。

    地址由环境变量驱动：本地开发默认使用 ``localhost``，
    Docker Compose 通过 ``ARXIV_SERVER_URL`` / ``DOCLING_SERVER_URL``
    注入容器服务名。
    """
    # 两个 MCP 服务均使用 SSE 传输；每次调用时读取环境变量，
    # 便于测试通过 monkeypatch 注入临时地址。
    return {
        "arxiv": {
            "url": get_env_str("ARXIV_SERVER_URL", DEFAULT_ARXIV_SERVER_URL),
            "transport": "sse",
        },
        "docling": {
            "url": get_env_str("DOCLING_SERVER_URL", DEFAULT_DOCLING_SERVER_URL),
            "transport": "sse",
        },
    }


def get_model() -> ChatOpenAI:
    """根据环境变量构建 DeepSeek 对话模型（OpenAI 兼容接口）。

    环境变量说明：
        DEEPSEEK_API_KEY: DeepSeek API 密钥（必填）。
        DEEPSEEK_BASE_URL: 接口基础地址，未配置或为空白时回退
            ``https://api.deepseek.com``。
        DEEPSEEK_MODEL: 模型名称，未配置或为空白时回退 ``deepseek-chat``。

    异常:
        ConfigurationError: 当 ``DEEPSEEK_API_KEY`` 缺失或为空白时抛出；
            错误信息仅包含变量名，绝不输出密钥内容。
    """
    api_key = get_env_str("DEEPSEEK_API_KEY", required=True)
    base_url = get_env_str("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)
    model = get_env_str("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
    # 使用 OpenAI 兼容客户端访问 DeepSeek；密钥仅在实例化时传入，不写入日志。
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
    )


def build_mcp_client() -> MultiServerMCPClient:
    """为已配置的 MCP 服务创建 ``MultiServerMCPClient``。"""
    return MultiServerMCPClient(get_mcp_server_urls())


def _stringify_content(content: Any) -> str:
    """将 LangChain 消息内容尽力转换为文本。

    安全处理普通字符串、多模态内容块列表
    （``{"type": "text", "text": "..."}``）以及 ``None``，
    保证 API 响应始终可 JSON 序列化。
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # 兼容多模态内容块列表：只提取 text 字段，忽略图片等不可 JSON 化的对象。
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def format_messages(messages: Iterable[Any]) -> list[dict[str, Any]]:
    """将 LangGraph 消息序列化为 ``[{type: content}]`` 字典列表。

    保持 Streamlit UI 使用的原有 API 契约，同时兼容非字符串内容块、
    dict 形式消息以及空消息。
    """
    formatted: list[dict[str, Any]] = []
    for message in messages:
        # 同时兼容 LangChain Message 对象（读取 type/content 属性）与 dict 形式。
        if isinstance(message, dict):
            message_type = message.get("type") or message.get("role")
            content = message.get("content")
        else:
            message_type = getattr(message, "type", None)
            content = getattr(message, "content", None)
        if not message_type:
            continue
        text = _stringify_content(content)
        # 跳过纯空白/空消息，避免前端渲染空回复或返回不可读结构。
        if not text.strip():
            continue
        formatted.append({str(message_type): text})
    return formatted


async def _load_mcp_tools(mcp_client: Any) -> list[Any]:
    """从 MCP 客户端加载工具列表，兼容同步与异步 ``get_tools()``。

    ``langchain-mcp-adapters`` 的 ``MultiServerMCPClient.get_tools()`` 是同步
    方法（返回 ``list[BaseTool]``），而测试替身可能提供异步方法；
    这里统一兼容两种实现，避免运行期出现 ``object list can't be used in 'await'``。
    """
    tools_result = mcp_client.get_tools()
    # langchain-mcp-adapters 的 get_tools() 为同步方法；测试替身可能返回协程，
    # 统一通过 inspect.isawaitable 判断，避免对 list 调用 await 报错。
    if inspect.isawaitable(tools_result):
        return await tools_result
    return tools_result


async def process_prompt(
    prompt: str,
    *,
    model: Any = None,
    mcp_client_factory: Callable[[], Any] | None = None,
    agent_factory: Callable[..., Any] | None = None,
) -> Dict[str, Any]:
    """为 ``prompt`` 运行研究 Agent，并返回序列化后的消息列表。

    参数:
        prompt: 自然语言研究问题。
        model: 可选的对话模型覆盖（测试/依赖注入）。
        mcp_client_factory: 可选工厂，返回 MCP 客户端（真实
            ``MultiServerMCPClient`` 或提供 ``get_tools()`` 的测试替身）。
        agent_factory: 可选工厂，等价于 ``create_react_agent``。

    异常:
        ValueError: ``prompt`` 为空白或超长。
        ConfigurationError: 必需的 LLM 环境变量缺失。
        RuntimeError: Agent 执行超过 ``RESEARCH_TIMEOUT`` 时抛出。
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("`prompt` must be a non-empty string.")
    # 先规范化空白并在执行昂贵 LLM/MCP 调用前完成长度校验，
    # 使直接调用 process_prompt 的路径也能得到一致的 422 语义。
    prompt = prompt.strip()
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError(
            f"`prompt` must be at most {MAX_PROMPT_LENGTH} characters long."
        )

    # 依赖工厂：默认使用真实 DeepSeek 模型与 MCP 客户端，
    # 测试/调用方可通过关键字参数替换为轻量替身。
    model_instance = model if model is not None else get_model()
    client_factory = mcp_client_factory or build_mcp_client
    make_agent = agent_factory or create_react_agent

    async def _run_agent(active_client: Any) -> Dict[str, Any]:
        """在已建立的 MCP 客户端会话上加载工具并执行一次 ReAct Agent。"""
        tools = await _load_mcp_tools(active_client)
        # 通过 state_modifier 注入系统提示，约束模型仅引用工具返回的真实链接。
        agent = make_agent(
            model_instance, tools, state_modifier=AGENT_SYSTEM_PROMPT
        )
        # 用 wait_for 给“LLM 规划 + 多轮工具调用”设置统一上限：超时后会
        # 取消当前协程并抛出 TimeoutError，这里统一转换为 RuntimeError，
        # 交由 /research 映射为脱敏的 502 响应，避免堆栈/上游细节泄漏。
        try:
            response = await asyncio.wait_for(
                agent.ainvoke(
                    # 单用户消息即包含 Streamlit 展平后的多轮历史；Agent 会自行
                    # 决定是否调用 search_arxiv / DocLing 工具。
                    {"messages": [{"role": "user", "content": prompt}]},
                    debug=False,
                ),
                timeout=RESEARCH_TIMEOUT,
            )
        except asyncio.TimeoutError as exc:
            logger.error(
                "Research request timed out after %s seconds", RESEARCH_TIMEOUT
            )
            raise RuntimeError(
                f"Research request timed out after {RESEARCH_TIMEOUT} seconds."
            ) from exc
        # 仅返回 ``{type: content}`` 列表，不把 LangMessage 内部对象暴露给前端。
        return {"messages": format_messages(response.get("messages", []))}

    mcp_client = client_factory()
    # 真实 MultiServerMCPClient 必须先通过 async with 建立 SSE 会话，
    # 且整个 Agent 调用期间必须保持会话打开，否则工具为空或调用失败。
    if isinstance(mcp_client, AbstractAsyncContextManager):
        async with mcp_client as connected_client:
            return await _run_agent(connected_client)

    # 测试替身可能直接提供 get_tools()/ainvoke()，无需建立异步上下文。
    return await _run_agent(mcp_client)


@app.get("/health")
async def health() -> dict[str, str]:
    """供 Docker Compose / 编排系统使用的存活探针。"""
    return {"status": "ok"}


@app.post("/research")
async def research(request: ResearchRequest):
    """使用 arXiv 与文档分析工具处理一次研究请求。

    错误映射：
    * ``ValueError`` -> 422：请求参数或业务校验失败；
    * ``ConfigurationError`` -> 503：缺少 DEEPSEEK_API_KEY 等必需配置；
    * 其他异常 -> 502：上游/Agent 失败或整体超时，响应内容已脱敏。
    """
    try:
        return await process_prompt(request.prompt)
    except ValueError as exc:
        # 保留可读校验信息给前端，便于用户理解问题（如 prompt 超长）。
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ConfigurationError as exc:
        # 配置异常只记录变量名/原因，绝不输出密钥实际取值。
        logger.error("Server configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        # 已构造好的 HTTP 异常直接透传，避免被下方通用分支改写为 502。
        raise
    except Exception as exc:
        # 禁止向 API 调用方泄漏堆栈/上游错误细节。
        logger.exception("Research request failed")
        raise HTTPException(
            status_code=502,
            detail="Failed to process the research request.",
        ) from exc


def main() -> None:
    """根据环境变量配置的 host/port 启动 API 服务。"""
    # 监听地址与端口在启动阶段校验，非法值由 get_env_* 直接抛 ConfigurationError。
    host = get_env_str("CLIENT_HOST", "0.0.0.0")
    port = get_env_int("CLIENT_PORT", 8080, minimum=1, maximum=65535)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    main()
