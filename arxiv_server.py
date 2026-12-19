"""ArXiv MCP 服务。

对外暴露 ``search_arxiv`` MCP 工具：按关键词检索 arXiv 论文，
并将每篇匹配的论文格式化为可读文本摘要返回。

工具执行严格的输入校验，将阻塞的网络/XML 解析工作放到工作线程执行
（避免阻塞 SSE 事件循环），并把底层异常包装为可读的错误信息，
不向调用方泄漏原始 traceback。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import arxiv
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from app_config import get_env_int, get_env_str

logger = logging.getLogger(__name__)

# 服务监听地址与端口由环境变量驱动（兼容 Docker 部署）。
SERVER_HOST = get_env_str("ARXIV_SERVER_HOST", "0.0.0.0")
SERVER_PORT = get_env_int("ARXIV_SERVER_PORT", 8000, minimum=1, maximum=65535)

# 对外暴露的 MCP 工具输入护栏（防止滥用/异常参数）。
MAX_RESULTS_UPPER_BOUND = 50
MAX_QUERY_LENGTH = 500

mcp = FastMCP(
    "Research Article Provider",
    host=SERVER_HOST,
    port=SERVER_PORT,
)


class Article(BaseModel):
    """单条 arXiv 检索结果的可序列化表示。"""

    title: str
    summary: str
    published_date: str
    pdf_link: Optional[str]

    @classmethod
    def from_arxiv_result(cls, result: arxiv.Result) -> "Article":
        """以防御式方式从 ``arxiv.Result`` 构造 :class:`Article`。

        缺失的链接、摘要或发布日期（可能出现在格式异常的 arXiv 条目中）
        会被归一化处理，而不是抛出 ``AttributeError``。
        """
        links = getattr(result, "links", None) or []
        pdf_links = [str(link) for link in links if "/pdf/" in str(link)]
        published = getattr(result, "published", None)
        published_date = published.strftime("%Y-%m-%d") if published is not None else ""
        return cls(
            title=getattr(result, "title", "") or "",
            summary=getattr(result, "summary", "") or "",
            published_date=published_date,
            pdf_link=pdf_links[0] if pdf_links else None,
        )

    def __str__(self) -> str:
        summary_preview = "\n".join(self.summary.splitlines()[:3])
        return (
            f"Title: {self.title}\n"
            f"Date: {self.published_date}\n"
            f"PDF Url: {self.pdf_link}\n\n"
            f"{summary_preview}\n[...]"
        )


def validate_search_arguments(query: Any, max_results: Any) -> tuple[str, int]:
    """校验并归一化传入 arXiv 搜索工具的参数。

    参数:
        query: 搜索关键词字符串。
        max_results: 期望返回的最大结果数量。

    返回:
        ``(normalized_query, max_results)`` 元组。

    异常:
        ValueError: 查询为空/超长，或 ``max_results`` 不是位于
            ``[1, MAX_RESULTS_UPPER_BOUND]`` 区间内的整数。
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("`query` must be a non-empty string.")
    normalized_query = query.strip()
    if len(normalized_query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"`query` must be at most {MAX_QUERY_LENGTH} characters long."
        )
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise ValueError("`max_results` must be an integer.")
    if max_results < 1 or max_results > MAX_RESULTS_UPPER_BOUND:
        raise ValueError(
            f"`max_results` must be between 1 and {MAX_RESULTS_UPPER_BOUND}."
        )
    return normalized_query, max_results


def get_articles_content(query: str, max_results: int) -> list[Article]:
    """检索 arXiv 并返回带有 PDF 链接的论文列表。

    保持为普通同步函数，便于异步 MCP 工具通过工作线程调用，
    也便于在单元测试中独立验证。
    """
    query, max_results = validate_search_arguments(query, max_results)
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    articles = (
        Article.from_arxiv_result(result) for result in client.results(search)
    )
    return [article for article in articles if article.pdf_link is not None]


@mcp.tool(
    name="search_arxiv",
    description="Get `max_results` articles for a given search query on Arxiv.",
)
async def get_articles(query: str, max_results: int) -> str:
    """根据查询词在 arXiv 获取 ``max_results`` 篇论文。"""
    # 先在事件循环内完成参数校验，非法参数无需再触发线程调度。
    normalized_query, validated_max_results = validate_search_arguments(
        query, max_results
    )
    logger.info(
        "Searching arXiv for '%s' (max_results=%s)",
        normalized_query,
        validated_max_results,
    )
    try:
        articles = await asyncio.to_thread(
            get_articles_content, normalized_query, validated_max_results
        )
    except ValueError:
        raise
    except Exception as exc:  # arxiv 客户端可能抛出网络/解析异常
        logger.exception("arXiv search failed for query '%s'", normalized_query)
        raise RuntimeError(f"Failed to search arXiv: {exc}") from exc

    logger.info("Found %d articles for query '%s'", len(articles), normalized_query)
    if not articles:
        return f"No articles found for query: {normalized_query}"
    return "\n\n-------\n\n".join(map(str, articles)).strip()


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    asyncio.run(mcp.run_sse_async())
