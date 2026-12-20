"""统一的 Mock 数据与测试替身工厂。

所有测试复用本模块提供的样例数据与伪实现，禁止在测试文件中零散硬编码
Mock 数据，保证 Mock 数据集中管理、可追溯、可复用。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_fixture_data(filename: str) -> Any:
    """加载 ``tests/fixtures/data`` 下的 JSON 样例数据。"""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


class FakeLink:
    """模拟 ``arxiv.Result.Link``：``str(link)`` 返回 href。"""

    def __init__(self, href: str) -> None:
        """保存链接地址，供 ``str(link)`` 还原真实 URL。"""
        self.href = href

    def __str__(self) -> str:
        """返回链接字符串（与真实 arxiv Link 行为一致）。"""
        return self.href


def make_raw_arxiv_result(spec: dict[str, Any]) -> SimpleNamespace:
    """根据 JSON 规格构造具备 ``arxiv.Result`` 属性结构的伪对象。"""
    published = (
        datetime.fromisoformat(spec["published"]) if spec.get("published") else None
    )
    return SimpleNamespace(
        title=spec.get("title", ""),
        summary=spec.get("summary", ""),
        published=published,
        links=[FakeLink(href) for href in spec.get("links", [])],
    )


def build_arxiv_results(filename: str = "arxiv_results.json") -> list[SimpleNamespace]:
    """构造一组伪 ``arxiv.Result`` 对象（含带/不带 PDF 链接的样例）。"""
    specs = load_fixture_data(filename)
    return [make_raw_arxiv_result(spec) for spec in specs]


def make_article(spec: dict[str, Any]) -> Any:
    """根据字典规格构造 ``arxiv_server.Article`` 实例。"""
    # 延迟导入，避免 fixtures 模块导入时触发服务模块的配置读取。
    from arxiv_server import Article

    return Article(**spec)


def make_articles(filename: str = "sample_articles.json") -> list[Any]:
    """构造一组 ``Article`` 实例。"""
    return [make_article(spec) for spec in load_fixture_data(filename)]


def make_agent_response(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """构造模拟 LangGraph 输出的消息对象列表（具备 type/content 属性）。"""
    return {
        "messages": [
            SimpleNamespace(type=message["type"], content=message["content"])
            for message in messages
        ]
    }


class CharEncoder:
    """将每个字符视为 1 个 token 的确定性编码器。

    避免单元测试依赖 tiktoken 在线下载编码文件，保证离线可重复执行。
    """

    def encode(self, text: str) -> list[str]:
        """把文本拆成单字符列表，使 token 数等于字符数。"""
        return list(text)


class FakeMCPClient:
    """模拟轻量 MCP 客户端：暴露异步 ``get_tools()``。"""

    def __init__(self, tools: list[Any] | None = None) -> None:
        """初始化工具列表并记录调用次数。"""
        self.tools = list(tools or [])
        self.get_tools_calls = 0

    async def get_tools(self) -> list[Any]:
        """异步返回工具列表，同时递增调用计数供断言验证。"""
        self.get_tools_calls += 1
        return self.tools


class FakeContextMCPClient:
    """模拟真实 ``MultiServerMCPClient``：需 ``async with`` 才能获取工具。

    只有进入异步上下文管理器后 ``get_tools()`` 才返回工具（同步方法），
    并在退出上下文后标记会话已关闭，用于验证 ``process_prompt`` 在
    Agent 执行期间保持 MCP 会话打开。
    """

    def __init__(self, tools: list[Any] | None = None) -> None:
        """初始化工具列表与进入/退出上下文计数。"""
        self.tools = list(tools or [])
        self.get_tools_calls = 0
        self.entered = 0
        self.exited = 0

    async def __aenter__(self) -> "FakeContextMCPClient":
        """进入 MCP 会话并标记会话已激活。"""
        self.entered += 1
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """退出 MCP 会话并标记会话已关闭。"""
        self.exited += 1

    def get_tools(self) -> list[Any]:
        """同步返回工具列表，模拟 langchain-mcp-adapters 0.0.5 的行为。"""
        self.get_tools_calls += 1
        if self.entered == 0 or self.exited > 0:
            raise RuntimeError("MCP session is not active")
        return self.tools


class FakeAgent:
    """模拟 LangGraph Agent：记录 ``ainvoke`` 参数并返回预设响应。"""

    def __init__(self, response: Any) -> None:
        """保存预设响应（可为异常对象，用于模拟 Agent 执行失败）。"""
        self.response = response
        self.calls: list[tuple[dict[str, Any], bool]] = []

    async def ainvoke(self, payload: dict[str, Any], debug: bool = False) -> Any:
        """记录调用参数；若预设值为异常则抛出，否则返回预设响应。"""
        self.calls.append((payload, debug))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeChatModel:
    """不发起真实请求的 LLM 占位模型，记录初始化参数。"""

    def __init__(self, **kwargs: Any) -> None:
        """保存构造参数并推导模型名称，供测试断言 DeepSeek 配置传递。"""
        self.kwargs = kwargs
        self.name = kwargs.get("model", "fake-model")
