"""统一 Mock 数据与测试替身导出。"""

from tests.fixtures.factories import (
    CharEncoder,
    FakeAgent,
    FakeChatModel,
    FakeContextMCPClient,
    FakeLink,
    FakeMCPClient,
    build_arxiv_results,
    load_fixture_data,
    make_agent_response,
    make_article,
    make_articles,
    make_raw_arxiv_result,
)

__all__ = [
    "CharEncoder",
    "FakeAgent",
    "FakeChatModel",
    "FakeContextMCPClient",
    "FakeLink",
    "FakeMCPClient",
    "build_arxiv_results",
    "load_fixture_data",
    "make_agent_response",
    "make_article",
    "make_articles",
    "make_raw_arxiv_result",
]
