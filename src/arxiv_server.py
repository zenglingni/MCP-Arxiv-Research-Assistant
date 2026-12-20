"""ArXiv MCP 服务。

对外暴露 ``search_arxiv`` MCP 工具：按关键词检索 arXiv 论文，
并将每篇匹配的论文格式化为可读文本摘要返回。

输出格式约定（供 ReAct Agent 直接引用，禁止模型自行拼接或编造链接）：
* ``Title`` / ``Date``：论文标题与发布日期；
* ``Abs Url``：来自 ``arxiv.Result.links`` 的 arXiv 摘要页真实链接；
* ``PDF Url``：来自 ``arxiv.Result.links`` 的 PDF 下载链接，DocLing 工具使用该链接解析全文；
* 摘要预览：最多保留摘要前 3 行，控制返回文本长度避免挤占 LLM 上下文。

工具执行严格的输入校验，将阻塞的网络/XML 解析工作放到工作线程执行
（避免阻塞 SSE 事件循环），并把底层异常包装为可读的错误信息，
不向调用方泄漏原始 traceback。

网络保护：
* :func:`build_arxiv_client` 为 ``arxiv.Client`` 内部的 ``requests.Session``
  注入单次请求超时（``ARXIV_REQUEST_TIMEOUT``，默认 15 秒）并限制重试次数
  （``ARXIV_NUM_RETRIES``，默认 1 次），避免 arXiv 不可达时长时间挂起；
* 网络参数在模块加载时从环境变量读取（支持 ``.env``），非法值会快速失败。
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import Any, Optional

import arxiv
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from app_config import get_env_float, get_env_int, get_env_str

logger = logging.getLogger(__name__)

# 加载 .env（已存在的环境变量优先），使可选检索参数也可在 .env 中配置。
load_dotenv()

# 服务监听地址与端口由环境变量驱动（兼容 Docker 部署）。
SERVER_HOST = get_env_str("ARXIV_SERVER_HOST", "0.0.0.0")
SERVER_PORT = get_env_int("ARXIV_SERVER_PORT", 8000, minimum=1, maximum=65535)

# arXiv API 网络保护参数（均可在 .env 或系统环境变量中覆盖）：
# * ARXIV_REQUEST_TIMEOUT：单次 HTTP 请求的 connect/read 超时秒数（默认 15，>= 1）；
# * ARXIV_NUM_RETRIES：请求失败后的最大重试次数（默认 1，范围 0~10，0 表示不重试）。
# arxiv.Client 默认创建的 requests.Session.get 不传 timeout，且默认重试 3 次；
# 当 arXiv 不可达时会在 TCP 建连阶段阻塞数分钟，从而拖垮上游 /research 请求。
DEFAULT_ARXIV_REQUEST_TIMEOUT = 15.0
DEFAULT_ARXIV_NUM_RETRIES = 1
ARXIV_REQUEST_TIMEOUT = get_env_float(
    "ARXIV_REQUEST_TIMEOUT", DEFAULT_ARXIV_REQUEST_TIMEOUT, minimum=1.0
)
ARXIV_NUM_RETRIES = get_env_int(
    "ARXIV_NUM_RETRIES", DEFAULT_ARXIV_NUM_RETRIES, minimum=0, maximum=10
)

# 对外暴露的 MCP 工具输入护栏（防止滥用/异常参数）。
MAX_RESULTS_UPPER_BOUND = 50
MAX_QUERY_LENGTH = 500

mcp = FastMCP(
    "Research Article Provider",
    host=SERVER_HOST,
    port=SERVER_PORT,
)


class Article(BaseModel):
    """单条 arXiv 检索结果的可序列化表示。

    字段说明：
        title: 论文标题；缺失时归一化为空字符串。
        summary: 论文摘要；渲染时最多展示前 3 行。
        published_date: 发布日期（``YYYY-MM-DD``）；缺失时为空字符串。
        pdf_link: PDF 下载链接，供 DocLing 工具解析全文；缺失的条目会在检索结果中被过滤。
        abs_link: arXiv 摘要页链接（``Abs Url``），供模型生成可点击的真实论文链接；
            格式异常或缺少 ``/abs/`` 链接时为 ``None``，但不会影响该条目本身。
    """

    title: str
    summary: str
    published_date: str
    pdf_link: Optional[str]
    abs_link: Optional[str] = None

    @classmethod
    def from_arxiv_result(cls, result: arxiv.Result) -> "Article":
        """以防御式方式从 ``arxiv.Result`` 构造 :class:`Article`。

        缺失的链接、摘要或发布日期（可能出现在格式异常的 arXiv 条目中）
        会被归一化处理，而不是抛出 ``AttributeError``。
        """
        # ``links`` 可能为 ``None`` 或缺失；先统一转成字符串再按路径区分：
        # /pdf/ 为 PDF 直链，/abs/ 为 arXiv 摘要页链接（两者都是真实返回值，
        # 后续会原样提供给模型，避免模型自行猜测编号）。
        links = getattr(result, "links", None) or []
        link_strings = [str(link) for link in links]
        pdf_links = [link for link in link_strings if "/pdf/" in link]
        abs_links = [link for link in link_strings if "/abs/" in link]
        # ``published`` 可能为 None，此时返回空日期占位而不抛异常。
        published = getattr(result, "published", None)
        published_date = published.strftime("%Y-%m-%d") if published is not None else ""
        return cls(
            title=getattr(result, "title", "") or "",
            summary=getattr(result, "summary", "") or "",
            published_date=published_date,
            pdf_link=pdf_links[0] if pdf_links else None,
            abs_link=abs_links[0] if abs_links else None,
        )

    def __str__(self) -> str:
        """渲染为 LLM 可读文本，包含真实 ``Abs Url`` 与 ``PDF Url``。"""
        # 摘要只取前 3 行，避免单篇论文占用过多上下文；完整摘要可由 PDF 解析获取。
        summary_preview = "\n".join(self.summary.splitlines()[:3])
        return (
            f"Title: {self.title}\n"
            f"Date: {self.published_date}\n"
            f"Abs Url: {self.abs_link}\n"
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
        # bool 是 int 的子类，必须显式排除，避免 True/False 被当作 1/0 通过校验。
        raise ValueError("`max_results` must be an integer.")
    if max_results < 1 or max_results > MAX_RESULTS_UPPER_BOUND:
        raise ValueError(
            f"`max_results` must be between 1 and {MAX_RESULTS_UPPER_BOUND}."
        )
    return normalized_query, max_results


def build_arxiv_client() -> arxiv.Client:
    """创建带请求超时与重试限制的 arXiv 客户端。

    ``arxiv.Client`` 内部的 ``requests.Session.get`` 默认不设置 timeout，
    当 arXiv 服务不可达时会长时间阻塞在 TCP 建连阶段。这里通过
    ``functools.partial`` 为底层 GET 请求注入默认超时，并配置最大重试次数，
    保证检索失败能够在有限时间内返回而不是挂起数分钟。

    ``ARXIV_REQUEST_TIMEOUT`` 同时约束连接建立与响应读取阶段；重试由
    ``arxiv.Client(num_retries=...)`` 控制，最坏总耗时约为
    ``(ARXIV_NUM_RETRIES + 1) * ARXIV_REQUEST_TIMEOUT``（不含退避间隔）。
    """
    client = arxiv.Client(num_retries=ARXIV_NUM_RETRIES)
    # arxiv.Client 在内部创建一个 requests.Session，查询（包括重试）都会
    # 复用同一个 session；给它的 get 绑定默认 timeout 后，client.results()
    # 发起的每次请求都会携带超时，无需修改第三方库源码。
    # 注意：_session 是 arxiv 的私有属性，目前 requirements.txt 已固定
    # arxiv==2.1.3，升级依赖时需通过单测确认该注入仍然生效。
    client._session.get = partial(
        client._session.get, timeout=ARXIV_REQUEST_TIMEOUT
    )
    return client


def get_articles_content(query: str, max_results: int) -> list[Article]:
    """检索 arXiv 并返回带有 PDF 链接的论文列表。

    保持为普通同步函数，便于异步 MCP 工具通过工作线程调用，
    也便于在单元测试中独立验证。
    """
    query, max_results = validate_search_arguments(query, max_results)
    # 每次检索使用独立客户端，确保线程间不共享 requests.Session，
    # 并始终应用当前加载的超时/重试配置。
    client = build_arxiv_client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    articles = (
        Article.from_arxiv_result(result) for result in client.results(search)
    )
    # 只返回包含 PDF 链接的条目：后续 extract_article_content / get_article_preview
    # 依赖 PDF URL，缺少该链接的结果无法进一步解析全文。
    return [article for article in articles if article.pdf_link is not None]


@mcp.tool(
    name="search_arxiv",
    description=(
        "Get `max_results` articles for a given search query on Arxiv. "
        "Each result includes verified `Abs Url` and `PDF Url` links that must be "
        "cited verbatim without fabricating arXiv identifiers."
    ),
)
async def get_articles(query: str, max_results: int) -> str:
    """根据查询词在 arXiv 获取 ``max_results`` 篇论文。

    返回值是带分隔符（``-------``）的文本列表，包含真实 ``Abs Url`` 与
    ``PDF Url``；无结果时返回明确提示而不是空字符串，便于模型区分
    “检索失败”和“没有匹配论文”。
    """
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
        # arxiv 客户端内部使用阻塞式 requests，放入工作线程避免阻塞 SSE 事件循环。
        articles = await asyncio.to_thread(
            get_articles_content, normalized_query, validated_max_results
        )
    except ValueError:
        # 参数/业务校验异常保留原始类型，直接返回给调用方以便定位输入问题。
        raise
    except Exception as exc:  # arxiv 客户端可能抛出网络/解析异常
        # 网络或 XML 解析异常统一包装为 RuntimeError 并保留日志堆栈，
        # 对外只暴露可读摘要，不泄漏底层 traceback。
        logger.exception("arXiv search failed for query '%s'", normalized_query)
        raise RuntimeError(f"Failed to search arXiv: {exc}") from exc

    logger.info("Found %d articles for query '%s'", len(articles), normalized_query)
    if not articles:
        return f"No articles found for query: {normalized_query}"
    return "\n\n-------\n\n".join(map(str, articles)).strip()


if __name__ == "__main__":  # pragma: no cover - 精简的命令行入口
    asyncio.run(mcp.run_sse_async())
