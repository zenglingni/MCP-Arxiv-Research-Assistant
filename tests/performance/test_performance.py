"""性能测试：以大裕量阈值校验热点路径无性能退化。

说明：阈值设置相对宽松，主要防止明显退化（如意外同步阻塞、算法复杂度
爆炸、死锁），而非精确基准测试，因此可在共享 CI 机器上稳定运行。
"""

from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

import arxiv_server
import client_server
import docling_server
import streamlit_app
from tests.fixtures.factories import (
    CharEncoder,
    FakeAgent,
    FakeChatModel,
    FakeMCPClient,
    make_agent_response,
)

pytestmark = pytest.mark.performance


# ---------------------------------------------------------------------------
# 纯函数吞吐
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
def test_search_argument_validation_throughput():
    """正向：5000 次参数校验在 1 秒内完成（无隐藏 I/O）。"""
    start = time.perf_counter()
    for _ in range(5000):
        arxiv_server.validate_search_arguments("  retrieval augmented  ", 5)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0


@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
def test_article_url_validation_throughput(monkeypatch):
    """正向：2000 次 URL 安全校验在 1 秒内完成。"""
    monkeypatch.delenv("DOCLING_ALLOWED_HOSTS", raising=False)
    start = time.perf_counter()
    for _ in range(2000):
        docling_server.validate_article_url("https://arxiv.org/pdf/1706.03762.pdf")
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0


@pytest.mark.boundary
@pytest.mark.core_path("docling_extract")
def test_first_lines_large_document_latency(monkeypatch):
    """边界：约 5 万字符文档的首片提取在 1 秒内完成且不超限。"""
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())
    large_text = ("paragraph of research content. " * 2000).strip()
    assert len(large_text) > 50_000

    start = time.perf_counter()
    preview = docling_server.first_lines(large_text, chunk_size=1536)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0
    assert 0 < len(preview) <= 1536


@pytest.mark.boundary
@pytest.mark.core_path("ui_chat")
def test_streamlit_helpers_process_long_history_quickly():
    """边界：对长对话历史的展平/解析在 1 秒内完成。"""
    messages = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"msg {index}"}
        for index in range(40)
    ]
    payload = {"messages": [{"ai": "answer " * 100} for _ in range(5)]}

    start = time.perf_counter()
    for _ in range(200):
        history = streamlit_app.build_message_history(messages)
        streamlit_app.extract_ai_response(payload)
        streamlit_app.error_detail({"detail": "boom"})
    elapsed = time.perf_counter() - start

    assert history.startswith("User:\nmsg 0")
    assert elapsed < 1.0


# ---------------------------------------------------------------------------
# 异步并发
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("arxiv_search")
async def test_arxiv_tool_concurrent_calls(monkeypatch, sample_articles):
    """正向：50 个并发 MCP 工具调用在线程池中完成且无死锁。"""
    monkeypatch.setattr(
        arxiv_server, "get_articles_content", lambda q, m: sample_articles
    )

    start = time.perf_counter()
    outputs = await asyncio.gather(
        *(arxiv_server.get_articles(f"query-{index}", 2) for index in range(50))
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0
    assert all("Attention Is All You Need" in output for output in outputs)


@pytest.mark.positive
@pytest.mark.core_path("docling_extract")
async def test_docling_preview_tool_concurrent_calls(monkeypatch):
    """正向：30 个并发预览调用在 2 秒内返回一致结果。"""
    monkeypatch.setattr(
        docling_server, "get_article_content_str", lambda url: "preview content " * 20
    )
    monkeypatch.setattr(docling_server, "_get_encoder", lambda: CharEncoder())

    start = time.perf_counter()
    outputs = await asyncio.gather(
        *(
            docling_server.get_article_first_lines(
                f"https://arxiv.org/pdf/{index}.pdf", chunk_size=32
            )
            for index in range(30)
        )
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0
    assert all(len(output) <= 32 for output in outputs)


# ---------------------------------------------------------------------------
# HTTP 接口延迟
# ---------------------------------------------------------------------------
@pytest.mark.positive
@pytest.mark.core_path("client_research")
def test_research_endpoint_repeated_requests_latency(monkeypatch):
    """正向：20 次 /research 请求在 2 秒内完成（含校验与序列化开销）。"""
    agent = FakeAgent(
        make_agent_response(
            [
                {"type": "human", "content": "q"},
                {"type": "ai", "content": "answer"},
            ]
        )
    )
    monkeypatch.setattr(client_server, "get_model", lambda: FakeChatModel())
    monkeypatch.setattr(client_server, "build_mcp_client", lambda: FakeMCPClient())
    monkeypatch.setattr(
        client_server, "create_react_agent", lambda model, tools, **kwargs: agent
    )
    client = TestClient(client_server.app)

    start = time.perf_counter()
    for index in range(20):
        response = client.post("/research", json={"prompt": f"question {index}"})
        assert response.status_code == 200
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0
