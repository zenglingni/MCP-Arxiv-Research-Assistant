"""MCP 协议层集成测试。

通过 FastMCP 实例的 ``list_tools`` / ``call_tool`` 验证工具注册信息、
参数 Schema、文本内容返回格式，以及非法参数与依赖错误以 ``ToolError``
形式暴露给 MCP 客户端的行为。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import arxiv_server
import docling_server
from tests.fixtures.factories import CharEncoder

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# arXiv MCP 服务
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
async def test_arxiv_mcp_lists_search_tool():
    """正向：arxiv MCP 服务暴露 search_arxiv 工具及其入参 Schema。"""
    tools = await arxiv_server.mcp.list_tools()
    assert [tool.name for tool in tools] == ["search_arxiv"]
    schema = tools[0].inputSchema
    assert set(schema["properties"]) == {"query", "max_results"}
    assert set(schema["required"]) == {"query", "max_results"}


@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
async def test_arxiv_mcp_call_tool_returns_formatted_articles(
    monkeypatch, sample_articles
):
    """正向：通过 MCP call_tool 调用 search_arxiv 返回格式化文本内容。"""
    monkeypatch.setattr(
        arxiv_server, "get_articles_content", lambda q, m: sample_articles
    )
    result = await arxiv_server.mcp.call_tool(
        "search_arxiv", {"query": "attention", "max_results": 2}
    )
    assert isinstance(result, list)
    assert len(result) == 1
    text = result[0].text
    assert "Title: Attention Is All You Need" in text
    assert "Title: Language Models are Few-Shot Learners" in text


@pytest.mark.boundary
@pytest.mark.core_path("arxiv_search")
async def test_arxiv_mcp_call_tool_empty_result_message(monkeypatch):
    """边界：无检索结果时通过 MCP 返回可读提示文本。"""
    monkeypatch.setattr(arxiv_server, "get_articles_content", lambda q, m: [])
    result = await arxiv_server.mcp.call_tool(
        "search_arxiv", {"query": "no such topic", "max_results": 1}
    )
    assert result[0].text == "No articles found for query: no such topic"


@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "", "max_results": 1},
        {"query": "rag", "max_results": 0},
        {"query": "rag", "max_results": 100},
    ],
)
async def test_arxiv_mcp_call_tool_invalid_arguments_raise_tool_error(arguments):
    """异常：非法参数以 ToolError 返回给 MCP 客户端。"""
    with pytest.raises(ToolError):
        await arxiv_server.mcp.call_tool("search_arxiv", arguments)


@pytest.mark.error
async def test_arxiv_mcp_call_tool_upstream_failure_raises_tool_error(monkeypatch):
    """异常：底层检索失败封装为 ToolError。"""

    def broken(query, max_results):
        """模拟底层 arXiv 检索失败（已包装的可读错误）。"""
        raise RuntimeError("Failed to search arXiv: timeout")

    monkeypatch.setattr(arxiv_server, "get_articles_content", broken)
    with pytest.raises(ToolError, match="Failed to search arXiv: timeout"):
        await arxiv_server.mcp.call_tool(
            "search_arxiv", {"query": "rag", "max_results": 1}
        )


# ---------------------------------------------------------------------------
# DocLing MCP 服务
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
async def test_docling_mcp_lists_both_tools():
    """正向：docling MCP 服务暴露全文提取与预览两个工具及默认参数。"""
    tools = await docling_server.mcp.list_tools()
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == {"extract_article_content", "get_article_preview"}
    preview_schema = by_name["get_article_preview"].inputSchema
    assert preview_schema["properties"]["chunk_size"]["default"] == 1536
    assert preview_schema["properties"]["chunk_size"]["type"] == "integer"


@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
async def test_docling_mcp_extract_returns_markdown(monkeypatch, sample_document_text):
    """正向：通过 MCP call_tool 调用 extract_article_content 返回 Markdown。"""

    class FakeConverter:
        """模拟 DocLing 转换器：校验传入 URL 并返回带首尾空白的 Markdown。"""

        def convert(self, url):
            """断言传入的是真实 arXiv PDF 链接，并返回模拟转换结果。"""
            assert url == "https://arxiv.org/pdf/1706.03762.pdf"
            return SimpleNamespace(
                document=SimpleNamespace(
                    export_to_markdown=lambda: f"  {sample_document_text}  "
                )
            )

    monkeypatch.setattr(
        docling_server, "get_document_converter", lambda: FakeConverter()
    )
    result = await docling_server.mcp.call_tool(
        "extract_article_content",
        {"article_url": "https://arxiv.org/pdf/1706.03762.pdf"},
    )
    assert result[0].text == sample_document_text


@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
async def test_docling_mcp_preview_truncates_content(monkeypatch):
    """正向：通过 MCP 调用 get_article_preview 返回受 chunk_size 限制的预览。"""
    monkeypatch.setattr(
        docling_server, "get_article_content_str", lambda url: "abcdefghij" * 10
    )
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())
    result = await docling_server.mcp.call_tool(
        "get_article_preview",
        {"article_url": "https://arxiv.org/pdf/1.pdf", "chunk_size": 5},
    )
    assert result[0].text == "abcde"


@pytest.mark.boundary
@pytest.mark.core_path("docling_extract")
async def test_docling_mcp_preview_uses_default_chunk_size(monkeypatch):
    """边界：未显式传 chunk_size 时按默认 1536 处理短文档。"""
    monkeypatch.setattr(docling_server, "get_article_content_str", lambda url: "short")
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())
    result = await docling_server.mcp.call_tool(
        "get_article_preview", {"article_url": "https://arxiv.org/pdf/1.pdf"}
    )
    assert result[0].text == "short"


@pytest.mark.error
@pytest.mark.core_path("docling_extract")
async def test_docling_mcp_blocks_ssrf_url_with_tool_error():
    """异常（安全）：MCP 层面对 localhost/私网 URL 返回 ToolError。"""
    with pytest.raises(ToolError, match="localhost"):
        await docling_server.mcp.call_tool(
            "extract_article_content", {"article_url": "http://localhost/secret.pdf"}
        )


@pytest.mark.error
async def test_docling_mcp_invalid_chunk_size_raises_tool_error():
    """异常：chunk_size 越界以 ToolError 返回。"""
    with pytest.raises(ToolError):
        await docling_server.mcp.call_tool(
            "get_article_preview",
            {"article_url": "https://arxiv.org/pdf/1.pdf", "chunk_size": 0},
        )
