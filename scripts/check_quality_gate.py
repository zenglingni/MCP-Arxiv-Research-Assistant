#!/usr/bin/env python3
"""质量门禁校验脚本。

读取 pytest 执行结果（``reports/test_results.json``）、覆盖率数据
（``reports/coverage.json``）与门禁清单（``tests/quality_gate_manifest.json``），
按硬性规则判定本次测试是否通过：

1. pytest 退出码必须为 0，失败/错误/跳过用例数不得超过阈值（默认均为 0）；
2. 行覆盖率 >= ``line_coverage_min``（默认 90%）；
3. 分支覆盖率 >= ``branch_coverage_min``（默认 85%）；
4. 每条核心业务路径的正向/边界/异常三类场景均需有通过用例覆盖。

校验结果会写入 ``reports/quality_gate.json`` 并以清晰的日志输出，
任一条件不满足时返回非零退出码以阻断 CI/钩子流水线。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
# 默认输入/输出路径：均由 scripts/run_tests.sh 统一生成到 reports/ 目录，
# 门禁清单 tests/quality_gate_manifest.json 为阈值与核心路径的唯一配置源。
DEFAULT_RESULTS = ROOT_DIR / "reports" / "test_results.json"
DEFAULT_COVERAGE = ROOT_DIR / "reports" / "coverage.json"
DEFAULT_MANIFEST = ROOT_DIR / "tests" / "quality_gate_manifest.json"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "quality_gate.json"
# 分层与场景枚举与 tests/conftest.py 的标记强校验保持一致。
LAYERS = ("unit", "integration", "e2e", "security", "performance")
SCENARIOS = ("positive", "boundary", "error")


def _load_json(path: Path) -> Any:
    """读取 JSON 文件，不存在或格式错误时抛出带上下文的异常。"""
    if not path.exists():
        raise FileNotFoundError(
            f"缺少必需文件: {path}（请先执行 pytest 生成测试与覆盖率报告）"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(covered: int, total: int) -> float:
    """计算百分比，总数为 0 时视为 100%。"""
    return round(covered / total * 100, 2) if total else 100.0


def _count_by_marker(
    tests: list[dict[str, Any]], field: str, allowed: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    """按标记（分层或场景）统计各状态用例数量。"""
    stats = {
        name: {"total": 0, "passed": 0, "failed": 0, "error": 0, "skipped": 0}
        for name in allowed
    }
    for test in tests:
        outcome = test.get("outcome", "unknown")
        # 一个用例可同时属于多个标记，因此分别累加每个命中的分层/场景。
        for name in test.get(field, []):
            if name not in stats:
                continue
            stats[name]["total"] += 1
            if outcome in stats[name]:
                stats[name][outcome] += 1
    return stats


def evaluate_gate(
    results: dict[str, Any],
    coverage: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """根据结果/覆盖率/清单计算门禁结论，返回结构化报告。"""
    gates = manifest.get("quality_gates", {})
    failures: list[str] = []

    summary = results.get("summary", {})
    passed = int(summary.get("passed", 0))
    failed = int(summary.get("failed", 0))
    errored = int(summary.get("error", 0))
    skipped = int(summary.get("skipped", 0))
    unknown = int(summary.get("unknown", 0))

    # ---- 1. 用例执行状态 ----
    exitstatus = results.get("pytest_exitstatus")
    if exitstatus != 0:
        failures.append(f"pytest 退出码非 0（exitstatus={exitstatus}），存在失败或用例收集错误。")
    limits = (
        ("failed", failed, int(gates.get("max_failed_tests", 0)), "失败"),
        ("error", errored, int(gates.get("max_errored_tests", 0)), "错误"),
        ("skipped", skipped, int(gates.get("max_skipped_tests", 0)), "跳过"),
        ("unknown", unknown, 0, "结果未知"),
    )
    for _key, count, limit, label in limits:
        if count > limit:
            failures.append(f"{label}用例数 {count} 超过允许上限 {limit}。")

    # ---- 2. 覆盖率门槛 ----
    totals = coverage.get("totals", {})
    line_coverage = _percent(
        int(totals.get("covered_lines", 0)), int(totals.get("num_statements", 0))
    )
    branch_coverage = _percent(
        int(totals.get("covered_branches", 0)), int(totals.get("num_branches", 0))
    )
    line_min = float(gates.get("line_coverage_min", 90.0))
    branch_min = float(gates.get("branch_coverage_min", 85.0))
    if line_coverage < line_min:
        failures.append(f"行覆盖率 {line_coverage:.2f}% 低于门槛 {line_min:.2f}%。")
    if branch_coverage < branch_min:
        failures.append(f"分支覆盖率 {branch_coverage:.2f}% 低于门槛 {branch_min:.2f}%。")

    # ---- 3. 核心业务路径场景覆盖 ----
    # 对清单中的每条核心路径，检查 required_scenarios 中每个场景
    # 至少有 min_tests 个“通过”的用例；未通过/跳过的用例不计入覆盖。
    tests: list[dict[str, Any]] = results.get("tests", [])
    min_tests = int(manifest.get("min_tests_per_core_scenario", 1))
    core_path_report: dict[str, Any] = {}
    for path_name, config in manifest.get("core_paths", {}).items():
        required = list(config.get("required_scenarios", SCENARIOS))
        scenario_counts: dict[str, int] = {}
        for scenario in required:
            matched = [
                test
                for test in tests
                if test.get("outcome") == "passed"
                and path_name in test.get("core_paths", [])
                and scenario in test.get("scenarios", [])
            ]
            scenario_counts[scenario] = len(matched)
            if len(matched) < min_tests:
                failures.append(
                    f"核心业务路径 '{path_name}' 的 {scenario} 场景通过用例数 "
                    f"{len(matched)} 少于要求 {min_tests}。"
                )
        core_path_report[path_name] = {
            "description": config.get("description", ""),
            "scenarios": scenario_counts,
        }

    # ---- 4. 分层与场景统计 ----
    layer_stats = _count_by_marker(tests, "layers", LAYERS)
    scenario_stats = _count_by_marker(tests, "scenarios", SCENARIOS)

    report: dict[str, Any] = {
        "passed": not failures,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "thresholds": {
            "line_coverage_min": line_min,
            "branch_coverage_min": branch_min,
            "max_failed_tests": int(gates.get("max_failed_tests", 0)),
            "max_errored_tests": int(gates.get("max_errored_tests", 0)),
            "max_skipped_tests": int(gates.get("max_skipped_tests", 0)),
            "min_tests_per_core_scenario": min_tests,
        },
        "metrics": {
            "pytest_exitstatus": exitstatus,
            "total_tests": len(tests),
            "passed_tests": passed,
            "failed_tests": failed,
            "errored_tests": errored,
            "skipped_tests": skipped,
            "unknown_tests": unknown,
            "line_coverage": line_coverage,
            "branch_coverage": branch_coverage,
            "covered_lines": int(totals.get("covered_lines", 0)),
            "num_statements": int(totals.get("num_statements", 0)),
            "covered_branches": int(totals.get("covered_branches", 0)),
            "num_branches": int(totals.get("num_branches", 0)),
        },
        "layer_stats": layer_stats,
        "scenario_stats": scenario_stats,
        "core_paths": core_path_report,
        "failures": failures,
    }
    return report


def _print_summary(report: dict[str, Any]) -> None:
    """在终端输出人类可读的门禁汇总表。"""
    metrics = report["metrics"]
    thresholds = report["thresholds"]
    print("=" * 68)
    print("质量门禁校验结果")
    print("=" * 68)

    status = "通过" if metrics["pytest_exitstatus"] == 0 else "未通过"
    print(
        f"[{status}] 用例执行: {metrics['passed_tests']} 通过 / "
        f"{metrics['failed_tests']} 失败 / {metrics['errored_tests']} 错误 / "
        f"{metrics['skipped_tests']} 跳过 (exitstatus={metrics['pytest_exitstatus']})"
    )
    line_ok = metrics["line_coverage"] >= thresholds["line_coverage_min"]
    print(
        f"[{'通过' if line_ok else '未通过'}] 行覆盖率: "
        f"{metrics['line_coverage']:.2f}% "
        f"({metrics['covered_lines']}/{metrics['num_statements']}, "
        f"门槛 >= {thresholds['line_coverage_min']:.2f}%)"
    )
    branch_ok = metrics["branch_coverage"] >= thresholds["branch_coverage_min"]
    print(
        f"[{'通过' if branch_ok else '未通过'}] 分支覆盖率: "
        f"{metrics['branch_coverage']:.2f}% "
        f"({metrics['covered_branches']}/{metrics['num_branches']}, "
        f"门槛 >= {thresholds['branch_coverage_min']:.2f}%)"
    )
    print("核心业务路径场景覆盖:")
    for path_name, info in report["core_paths"].items():
        scenario_text = ", ".join(
            f"{scenario}={count}" for scenario, count in info["scenarios"].items()
        )
        print(f"  - {path_name}: {scenario_text}  # {info['description']}")
    print("分层用例分布:")
    for layer, stats in report["layer_stats"].items():
        print(
            f"  - {layer}: total={stats['total']}, passed={stats['passed']}, "
            f"failed={stats['failed']}, error={stats['error']}"
        )

    if report["failures"]:
        print("-" * 68)
        print("未通过原因:")
        for index, reason in enumerate(report["failures"], start=1):
            print(f"  {index}. {reason}")
    print("-" * 68)
    print(f"最终结论: {'通过' if report['passed'] else '未通过'}")
    print("=" * 68)


def main(argv: list[str] | None = None) -> int:
    """命令行入口：解析参数、执行门禁评估并写出 JSON 报告。"""
    parser = argparse.ArgumentParser(description="测试质量门禁校验")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    try:
        results = _load_json(args.results)
        coverage = _load_json(args.coverage)
        manifest = _load_json(args.manifest)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"[门禁错误] {exc}", file=sys.stderr)
        return 2

    report = evaluate_gate(results, coverage, manifest)
    # 确保输出目录存在（例如首次在干净环境直接运行门禁脚本时）。
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _print_summary(report)
    print(f"门禁报告已写入: {args.output}")
    # 退出码 0 表示通过，1 表示门禁不通过；输入文件错误时上面已返回 2。
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
