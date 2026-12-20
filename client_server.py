"""MCP 研究助手的 FastAPI 协调服务。

对外提供 HTTP API（``POST /research``），通过 LangGraph ReAct Agent
协调 arXiv 与 DocLing 两个 MCP 服务完成研究问答；
同时提供 ``GET /health`` 存活探针供 Docker Compose / 编排系统使用。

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

DEFAULT_ARXIV_SERVER_URL = "http://localhost:8000/sse"
DEFAULT_DOCLING_SERVER_URL = "http://localhost:8001/sse"
# DeepSeek OpenAI 兼容接口的默认地址与默认对话模型（可通过环境变量覆盖）
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
MAX_PROMPT_LENGTH = 8000
# 单次 /research 整体执行上限（秒），覆盖 LLM 规划、MCP 工具调用与内部重试。
# 默认 120 秒：既给正常的多步研究流程留出余量，又必须小于 Streamlit 的
# RESEARCH_API_TIMEOUT（默认 300 秒），确保后端超时返回的 502 能先于前端
# 的 Read timed out 被接收。可通过环境变量 RESEARCH_TIMEOUT 覆盖（>= 1）。
DEFAULT_RESEARCH_TIMEOUT = 120.0
RESEARCH_TIMEOUT = get_env_float(
    "RESEARCH_TIMEOUT", DEFAULT_RESEARCH_TIMEOUT, minimum=1.0
)


class ResearchRequest(BaseModel):
    """``POST /research`` 的请求体，带严格长度与空白校验。"""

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


app = FastAPI(title="Research Assistant API")


def get_mcp_server_urls() -> dict[str, dict[str, str]]:
    """返回 MCP 服务连接配置。

    地址由环境变量驱动：本地开发默认使用 ``localhost``，
    Docker Compose 通过 ``ARXIV_SERVER_URL`` / ``DOCLING_SERVER_URL``
    注入容器服务名。
    """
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
        if isinstance(message, dict):
            message_type = message.get("type") or message.get("role")
            content = message.get("content")
        else:
            message_type = getattr(message, "type", None)
            content = getattr(message, "content", None)
        if not message_type:
            continue
        text = _stringify_content(content)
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
    prompt = prompt.strip()
    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError(
            f"`prompt` must be at most {MAX_PROMPT_LENGTH} characters long."
        )

    model_instance = model if model is not None else get_model()
    client_factory = mcp_client_factory or build_mcp_client
    make_agent = agent_factory or create_react_agent

    async def _run_agent(active_client: Any) -> Dict[str, Any]:
        """在已建立的 MCP 客户端会话上加载工具并执行一次 ReAct Agent。"""
        tools = await _load_mcp_tools(active_client)
        agent = make_agent(model_instance, tools)
        # 用 wait_for 给“LLM 规划 + 多轮工具调用”设置统一上限：超时后会
        # 取消当前协程并抛出 TimeoutError，这里统一转换为 RuntimeError，
        # 交由 /research 映射为脱敏的 502 响应，避免堆栈/上游细节泄漏。
        try:
            response = await asyncio.wait_for(
                agent.ainvoke(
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
        return {"messages": format_messages(response.get("messages", []))}

    mcp_client = client_factory()
    # 真实 MultiServerMCPClient 必须先通过 async with 建立 SSE 会话，
    # 且整个 Agent 调用期间必须保持会话打开，否则工具为空或调用失败。
    if isinstance(mcp_client, AbstractAsyncContextManager):
        async with mcp_client as connected_client:
            return await _run_agent(connected_client)

    return await _run_agent(mcp_client)


@app.get("/health")
async def health() -> dict[str, str]:
    """供 Docker Compose / 编排系统使用的存活探针。"""
    return {"status": "ok"}


@app.post("/research")
async def research(request: ResearchRequest):
    """使用 arXiv 与文档分析工具处理一次研究请求。"""
    try:
        return await process_prompt(request.prompt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ConfigurationError as exc:
        logger.error("Server configuration error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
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
    host = get_env_str("CLIENT_HOST", "0.0.0.0")
    port = get_env_int("CLIENT_PORT", 8080, minimum=1, maximum=65535)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    main()
