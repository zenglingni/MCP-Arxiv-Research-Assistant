"""pytest 全局配置与公共 fixture。

职责说明：
1. 在收集阶段强制校验每个用例的分层标记（unit/integration/e2e/security/
   performance）与场景标记（positive/boundary/error），保证测试组织规范统一；
2. 提供跨测试复用的 Mock 数据/fixture（统一来源于 ``tests/fixtures``）；
3. 在会话结束时把用例执行结果与标记写入 ``reports/test_results.json``，
   供质量门禁脚本校验“用例通过情况 + 核心路径正/边/异常场景覆盖”。
   该文件只允许全量运行覆盖，定向执行（``-m`` / ``-k`` / 指定文件）不会
   破坏最近一次正式门禁数据。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.factories import (
    FakeChatModel,
    FakeMCPClient,
    build_arxiv_results,
    load_fixture_data,
    make_articles,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"

LAYER_MARKERS = {"unit", "integration", "e2e", "security", "performance"}
SCENARIO_MARKERS = {"positive", "boundary", "error"}

# 收集阶段生成的用例元数据与运行阶段记录的执行结果
_collected_manifest: list[dict[str, Any]] = []
_outcomes: dict[str, dict[str, Any]] = {}


def pytest_collection_modifyitems(config, items) -> None:
    """收集阶段：记录每个用例的标记并强制校验分层/场景标记完备性。"""
    global _collected_manifest
    _collected_manifest = []
    errors: list[str] = []

    for item in items:
        marker_names = {marker.name for marker in item.iter_markers()}
        layers = sorted(marker_names & LAYER_MARKERS)
        scenarios = sorted(marker_names & SCENARIO_MARKERS)
        core_paths: list[str] = []
        for marker in item.iter_markers(name="core_path"):
            core_paths.extend(str(arg) for arg in marker.args)
        core_paths = sorted(set(core_paths))

        if not layers:
            errors.append(
                f"{item.nodeid} 缺少分层标记 (unit/integration/e2e/security/performance)"
            )
        if not scenarios:
            errors.append(
                f"{item.nodeid} 缺少场景标记 (positive/boundary/error)"
            )
        _collected_manifest.append(
            {
                "nodeid": item.nodeid,
                "layers": layers,
                "scenarios": scenarios,
                "core_paths": core_paths,
            }
        )

    if errors:
        raise pytest.UsageError("测试标记规范校验失败:\n" + "\n".join(errors))


def pytest_runtest_logreport(report) -> None:
    """记录每个用例 setup/call/teardown 阶段的最终结果与耗时。"""
    entry = _outcomes.setdefault(
        report.nodeid, {"outcome": "passed", "duration": 0.0, "error": ""}
    )
    entry["duration"] += float(getattr(report, "duration", 0.0) or 0.0)
    if report.when == "call":
        entry["outcome"] = report.outcome
        if report.failed:
            entry["error"] = str(report.longrepr)[-2000:]
    elif report.when == "setup":
        if report.failed:
            entry["outcome"] = "error"
            entry["error"] = str(report.longrepr)[-2000:]
        elif report.skipped:
            entry["outcome"] = "skipped"
            entry["error"] = str(report.longrepr)[-500:]
    elif report.when == "teardown" and report.failed:
        entry["outcome"] = "error"
        entry["error"] = str(report.longrepr)[-2000:]


def _should_write_formal_results(config) -> bool:
    """判断当前是否为全量测试运行。

    仅全量测试写入 ``reports/test_results.json``，避免 ``-m`` / ``-k`` /
    指定测试文件或 xdist worker 等定向执行覆盖正式门禁数据。
    """
    # -m / -k 等表达式只执行用例子集，不能覆盖正式全量门禁数据。
    if getattr(config.option, "markexpr", "") or getattr(config.option, "keyword", ""):
        return False
    # pytest-xdist 的 worker 只负责分片执行，由主进程汇总后再统一写文件。
    if hasattr(config, "workerinput"):
        return False
    # 命令行出现非 '-' 开头的参数时，说明指定了目录/文件/nodeid，属于定向执行。
    for arg in config.invocation_params.args:
        if not str(arg).startswith("-"):
            return False
    return True


def pytest_sessionfinish(session, exitstatus) -> None:
    """会话结束：输出结果 JSON 供质量门禁与报告生成脚本消费。

    仅全量运行写入；定向执行提前返回，保留最近一次全量运行的数据。
    """
    if not _should_write_formal_results(session.config):
        return
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tests: list[dict[str, Any]] = []
    for meta in _collected_manifest:
        outcome = _outcomes.get(
            meta["nodeid"], {"outcome": "unknown", "duration": 0.0, "error": ""}
        )
        tests.append({**meta, **outcome})
    summary = {
        status: sum(1 for test in tests if test["outcome"] == status)
        for status in ("passed", "failed", "error", "skipped", "unknown")
    }
    payload = {
        "pytest_exitstatus": int(exitstatus),
        "summary": summary,
        "tests": tests,
    }
    (REPORTS_DIR / "test_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


@pytest.fixture
def project_root() -> Path:
    """返回项目根目录路径。"""
    return ROOT_DIR


@pytest.fixture
def raw_arxiv_results():
    """返回一组伪 arxiv.Result 对象（来自统一 JSON 样例数据）。"""
    return build_arxiv_results()


@pytest.fixture
def sample_articles():
    """返回一组 arxiv_server.Article 实例。"""
    return make_articles()


@pytest.fixture
def sample_document_text() -> str:
    """返回用于文档转换测试的 Markdown 样例文本。"""
    return load_fixture_data("sample_document.json")["markdown"]


@pytest.fixture
def agent_responses() -> dict[str, Any]:
    """返回用于客户端/UI 测试的 Agent 响应样例数据。"""
    return load_fixture_data("agent_responses.json")


@pytest.fixture
def fake_chat_model_cls():
    """返回 FakeChatModel 类（用于替换真实 ChatOpenAI）。"""
    return FakeChatModel


@pytest.fixture
def fake_mcp_client() -> FakeMCPClient:
    """返回带两个示例工具的 FakeMCPClient 实例。"""
    return FakeMCPClient(tools=["search_arxiv", "extract_article_content"])
