"""arxiv_server 单元测试。

覆盖 Article 数据模型转换与格式化、搜索参数校验、arxiv 客户端调用过滤、
请求超时/重试配置注入与环境变量校验、异步 MCP 工具的正常/空结果/依赖异常
处理，以及服务端口配置校验。
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import requests

import arxiv_server
from app_config import ConfigurationError

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Article 模型
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
def test_article_from_arxiv_result_builds_fields(raw_arxiv_results):
    """正向：从 arxiv 结果中提取标题、摘要、日期与 Abs/PDF 链接。"""
    article = arxiv_server.Article.from_arxiv_result(raw_arxiv_results[0])
    assert article.title == "Attention Is All You Need"
    assert article.published_date == "2017-06-12"
    assert article.abs_link == "http://arxiv.org/abs/1706.03762"
    assert article.pdf_link == "http://arxiv.org/pdf/1706.03762v5"


@pytest.mark.boundary
def test_article_from_arxiv_result_handles_missing_fields():
    """边界：缺失链接/摘要/日期时进行防御式归一化而非抛异常。"""
    broken_result = SimpleNamespace(
        title=None, summary=None, published=None, links=None
    )
    article = arxiv_server.Article.from_arxiv_result(broken_result)
    assert article.title == ""
    assert article.summary == ""
    assert article.published_date == ""
    assert article.pdf_link is None
    assert article.abs_link is None


@pytest.mark.boundary
def test_article_from_arxiv_result_picks_first_pdf_link():
    """边界：存在多个 PDF 链接时取第一个。"""
    result = SimpleNamespace(
        title="T",
        summary="S",
        published=None,
        links=["https://arxiv.org/pdf/first.pdf", "https://arxiv.org/pdf/second.pdf"],
    )
    article = arxiv_server.Article.from_arxiv_result(result)
    assert article.pdf_link == "https://arxiv.org/pdf/first.pdf"


@pytest.mark.positive
def test_article_str_formats_preview(sample_articles):
    """正向：__str__ 输出标题/日期/PDF 链接及摘要前三行预览。"""
    rendered = str(sample_articles[0])
    assert "Title: Attention Is All You Need" in rendered
    assert "Date: 2017-06-12" in rendered
    assert "Abs Url: http://arxiv.org/abs/1706.03762" in rendered
    assert "PDF Url: http://arxiv.org/pdf/1706.03762v5" in rendered
    assert "First line of the abstract." in rendered
    assert "Third line of the abstract." in rendered
    assert "Fourth line should be truncated." not in rendered
    assert rendered.endswith("[...]")


@pytest.mark.boundary
def test_article_str_handles_empty_summary():
    """边界：空摘要时仍生成完整结构且不崩溃。"""
    article = arxiv_server.Article(
        title="Empty", summary="", published_date="", pdf_link=None
    )
    rendered = str(article)
    assert "Title: Empty" in rendered
    assert "Abs Url: None" in rendered
    assert "PDF Url: None" in rendered
    assert rendered.endswith("[...]")


# ---------------------------------------------------------------------------
# validate_search_arguments
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
def test_validate_search_arguments_normalizes_query():
    """正向：去除查询词首尾空白并透传 max_results。"""
    query, max_results = arxiv_server.validate_search_arguments("  retrieval augmented  ", 5)
    assert query == "retrieval augmented"
    assert max_results == 5


@pytest.mark.boundary
@pytest.mark.core_path("arxiv_search")
@pytest.mark.parametrize(
    "query, max_results",
    [
        ("a", 1),
        ("x" * arxiv_server.MAX_QUERY_LENGTH, arxiv_server.MAX_RESULTS_UPPER_BOUND),
    ],
)
def test_validate_search_arguments_accepts_boundaries(query, max_results):
    """边界：长度为上限/结果数为 1 与上限时应被接受。"""
    normalized_query, normalized_max = arxiv_server.validate_search_arguments(
        query, max_results
    )
    assert normalized_query == query
    assert normalized_max == max_results


@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
@pytest.mark.parametrize(
    "query, max_results",
    [
        (None, 5),
        ("", 5),
        ("   ", 5),
        (123, 5),
        ("x" * (arxiv_server.MAX_QUERY_LENGTH + 1), 5),
        ("rag", 0),
        ("rag", -1),
        ("rag", arxiv_server.MAX_RESULTS_UPPER_BOUND + 1),
        ("rag", True),
        ("rag", "5"),
        ("rag", 1.5),
    ],
)
def test_validate_search_arguments_rejects_invalid(query, max_results):
    """异常：空/超长/非字符串查询或非法 max_results 均应抛出 ValueError。"""
    with pytest.raises(ValueError):
        arxiv_server.validate_search_arguments(query, max_results)


# ---------------------------------------------------------------------------
# build_arxiv_client / get_articles_content
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
def test_build_arxiv_client_injects_timeout_and_retries(monkeypatch):
    """正向：为 arxiv 客户端注入请求超时与最大重试次数。

    通过替换 ``requests.Session.get`` 捕获参数，验证 partial 确实将默认
    ``timeout`` 传递到底层请求，同时校验 ``num_retries`` 生效。
    """
    captured: dict = {}

    def fake_get(self, url, **kwargs):
        """记录 session.get 请求的 URL 与参数，模拟 arXiv 网络响应。"""
        # 模拟 arxiv.Client 内部通过 session.get 发起的查询请求。
        captured["url"] = url
        captured["kwargs"] = kwargs
        return "fake-response"

    monkeypatch.setattr(requests.Session, "get", fake_get)
    client = arxiv_server.build_arxiv_client()

    assert client.num_retries == arxiv_server.ARXIV_NUM_RETRIES
    assert client._session.get("https://example.test/query") == "fake-response"
    assert captured["url"] == "https://example.test/query"
    # 配置只在 build_arxiv_client 中注入一次，请求时必须带上 timeout。
    assert captured["kwargs"] == {"timeout": arxiv_server.ARXIV_REQUEST_TIMEOUT}


@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
def test_get_articles_content_filters_results_without_pdf(monkeypatch, raw_arxiv_results):
    """正向：调用 arxiv 客户端并过滤掉没有 PDF 链接的结果。"""
    captured: dict = {}

    class FakeClient:
        """伪 arxiv 客户端：记录 Search 对象并返回预设结果列表。"""

        def results(self, search):
            """记录传入的检索对象并返回固定结果。"""
            captured["search"] = search
            return raw_arxiv_results

    class FakeSearch:
        """伪 arxiv.Search：保存构造参数供断言校验。"""

        def __init__(self, **kwargs):
            """保存构造参数供测试断言。"""
            captured["kwargs"] = kwargs

    monkeypatch.setattr(arxiv_server, "build_arxiv_client", lambda: FakeClient())
    monkeypatch.setattr(arxiv_server.arxiv, "Search", FakeSearch)

    articles = arxiv_server.get_articles_content("  transformers ", 3)

    # 3 条模拟结果中有 1 条没有 PDF 链接，应被过滤
    assert len(articles) == 2
    assert all(article.pdf_link for article in articles)
    assert captured["kwargs"]["query"] == "transformers"
    assert captured["kwargs"]["max_results"] == 3
    assert captured["kwargs"]["sort_by"] == arxiv_server.arxiv.SortCriterion.Relevance


@pytest.mark.boundary
@pytest.mark.core_path("arxiv_search")
def test_get_articles_content_returns_empty_when_no_pdf_links(monkeypatch):
    """边界：所有结果都缺少 PDF 链接时返回空列表。"""
    result_without_pdf = SimpleNamespace(
        title="No PDF",
        summary="S",
        published=None,
        links=["https://arxiv.org/abs/1234.5678"],
    )

    class FakeClient:
        """伪 arxiv 客户端：始终返回缺少 PDF 链接的结果。"""

        def results(self, search):
            """直接返回缺少 PDF 链接的固定结果。"""
            return [result_without_pdf]

    monkeypatch.setattr(arxiv_server, "build_arxiv_client", lambda: FakeClient())
    monkeypatch.setattr(
        arxiv_server.arxiv, "Search", lambda **kwargs: SimpleNamespace(**kwargs)
    )

    assert arxiv_server.get_articles_content("query", 1) == []


@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
def test_get_articles_content_validates_before_network(monkeypatch):
    """异常：参数非法时不创建网络客户端，直接抛出 ValueError。"""
    client_called = {"count": 0}

    def fake_client():
        """替换 build_arxiv_client，若被调用则计数以证明校验先于联网。"""
        client_called["count"] += 1
        return SimpleNamespace()

    monkeypatch.setattr(arxiv_server, "build_arxiv_client", fake_client)
    with pytest.raises(ValueError):
        arxiv_server.get_articles_content("", 5)
    assert client_called["count"] == 0


# ---------------------------------------------------------------------------
# get_articles 异步 MCP 工具
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
async def test_get_articles_formats_multiple_articles(monkeypatch, sample_articles):
    """正向：多篇论文按分隔符拼接返回。"""
    calls = []

    def fake_content(query, max_results):
        """记录调用参数并返回样例论文列表。"""
        calls.append((query, max_results))
        return sample_articles

    monkeypatch.setattr(arxiv_server, "get_articles_content", fake_content)
    output = await arxiv_server.get_articles("  rag ", 2)

    assert calls == [("rag", 2)]
    assert "Title: Attention Is All You Need" in output
    assert "-------" in output
    assert "Title: Language Models are Few-Shot Learners" in output


@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
async def test_get_articles_single_article_has_no_separator(monkeypatch, sample_articles):
    """正向：单篇论文返回时不含分隔符。"""
    monkeypatch.setattr(
        arxiv_server, "get_articles_content", lambda q, m: [sample_articles[0]]
    )
    output = await arxiv_server.get_articles("rag", 1)
    assert "Title: Attention Is All You Need" in output
    assert "-------" not in output


@pytest.mark.boundary
@pytest.mark.core_path("arxiv_search")
async def test_get_articles_returns_friendly_message_when_empty(monkeypatch):
    """边界：无检索结果时返回可读提示而非空字符串。"""
    monkeypatch.setattr(arxiv_server, "get_articles_content", lambda q, m: [])
    output = await arxiv_server.get_articles("unknown-topic", 5)
    assert output == "No articles found for query: unknown-topic"


@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
async def test_get_articles_rejects_invalid_arguments(monkeypatch):
    """异常：非法参数在进入线程前即被拒绝。"""
    called = {"flag": False}
    monkeypatch.setattr(
        arxiv_server, "get_articles_content", lambda q, m: called.__setitem__("flag", True)
    )
    with pytest.raises(ValueError):
        await arxiv_server.get_articles("", 5)
    assert called["flag"] is False


@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
async def test_get_articles_propagates_validation_error_from_worker(monkeypatch):
    """异常：线程内抛出的 ValueError（如参数校验失败）应原样透传。"""

    def bad_content(query, max_results):
        """模拟校验失败的底层函数，抛出声明的 ValueError。"""
        raise ValueError("`query` must be a non-empty string.")

    monkeypatch.setattr(arxiv_server, "get_articles_content", bad_content)
    with pytest.raises(ValueError, match="`query`"):
        await arxiv_server.get_articles("rag", 1)


@pytest.mark.error
@pytest.mark.core_path("arxiv_search")
async def test_get_articles_wraps_upstream_failures(monkeypatch):
    """异常：底层网络/解析异常被包装为带上下文的 RuntimeError。"""

    def broken_content(query, max_results):
        """模拟网络异常，验证上层将其包装为 RuntimeError。"""
        raise OSError("network unreachable")

    monkeypatch.setattr(arxiv_server, "get_articles_content", broken_content)
    with pytest.raises(RuntimeError, match="Failed to search arXiv: network unreachable"):
        await arxiv_server.get_articles("rag", 5)


# ---------------------------------------------------------------------------
# 服务配置
# ---------------------------------------------------------------------------
@pytest.mark.positive
def test_server_defaults_match_expected_port():
    """正向：默认监听地址与端口符合文档约定。"""
    assert arxiv_server.SERVER_HOST == "0.0.0.0"
    assert arxiv_server.SERVER_PORT == 8000


@pytest.mark.boundary
def test_arxiv_client_env_overrides_are_loaded(monkeypatch):
    """边界：环境变量可覆盖 arXiv 请求超时与重试次数。"""
    monkeypatch.setenv("ARXIV_REQUEST_TIMEOUT", "5.5")
    monkeypatch.setenv("ARXIV_NUM_RETRIES", "2")
    try:
        # 配置常量在模块导入时读取，需 reload 触发重新解析环境变量。
        reloaded = importlib.reload(arxiv_server)
        assert reloaded.ARXIV_REQUEST_TIMEOUT == 5.5
        assert reloaded.ARXIV_NUM_RETRIES == 2
    finally:
        monkeypatch.delenv("ARXIV_REQUEST_TIMEOUT", raising=False)
        monkeypatch.delenv("ARXIV_NUM_RETRIES", raising=False)
        importlib.reload(arxiv_server)


@pytest.mark.error
@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [("ARXIV_REQUEST_TIMEOUT", "0"), ("ARXIV_NUM_RETRIES", "-1")],
)
def test_arxiv_client_rejects_invalid_env(monkeypatch, env_name, env_value):
    """异常：非法超时/重试配置在模块加载阶段快速失败。"""
    monkeypatch.setenv(env_name, env_value)
    try:
        # 0 秒超时或负数重试属于非法范围，应在导入时抛 ConfigurationError。
        with pytest.raises(ConfigurationError):
            importlib.reload(arxiv_server)
    finally:
        monkeypatch.delenv(env_name, raising=False)
        importlib.reload(arxiv_server)


@pytest.mark.boundary
def test_server_port_env_override_is_loaded(monkeypatch):
    """边界：环境变量可覆盖默认端口/主机。"""
    monkeypatch.setenv("ARXIV_SERVER_HOST", "127.0.0.1")
    monkeypatch.setenv("ARXIV_SERVER_PORT", "9000")
    try:
        reloaded = importlib.reload(arxiv_server)
        assert reloaded.SERVER_HOST == "127.0.0.1"
        assert reloaded.SERVER_PORT == 9000
    finally:
        monkeypatch.delenv("ARXIV_SERVER_HOST", raising=False)
        monkeypatch.delenv("ARXIV_SERVER_PORT", raising=False)
        importlib.reload(arxiv_server)


@pytest.mark.error
def test_server_rejects_invalid_port_env(monkeypatch):
    """异常：非法端口配置在模块加载阶段快速失败。"""
    monkeypatch.setenv("ARXIV_SERVER_PORT", "not-a-port")
    try:
        with pytest.raises(ConfigurationError):
            importlib.reload(arxiv_server)
    finally:
        monkeypatch.delenv("ARXIV_SERVER_PORT", raising=False)
        importlib.reload(arxiv_server)
