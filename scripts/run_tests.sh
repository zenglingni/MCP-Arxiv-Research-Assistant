#!/usr/bin/env bash
# 一键执行全量测试、覆盖率采集与质量门禁校验。
# 用法：
#   bash scripts/run_tests.sh                # 全量测试 + 门禁
#   bash scripts/run_tests.sh -q             # 附加 pytest 参数
#   PYTHON=python3 bash scripts/run_tests.sh # 指定解释器
# 产物统一写入 reports/，日志同时落盘 reports/pytest.log 与 reports/quality_gate.log。

set -uo pipefail

cd "$(dirname "$0")/.."
mkdir -p reports

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi

echo "[run_tests] 使用 Python 解释器: $PY"

set -o pipefail
"$PY" -m pytest "$@" 2>&1 | tee reports/pytest.log
PYTEST_STATUS=${PIPESTATUS[0]}

echo "[run_tests] pytest 退出码: ${PYTEST_STATUS}，开始校验质量门禁..."
"$PY" scripts/check_quality_gate.py 2>&1 | tee reports/quality_gate.log
GATE_STATUS=${PIPESTATUS[0]}

if [[ "$PYTEST_STATUS" -ne 0 ]]; then
  echo "[run_tests] 测试未通过（exit=${PYTEST_STATUS}），详细失败原因见 reports/pytest.log 与 reports/pytest-report.html"
  exit "$PYTEST_STATUS"
fi

if [[ "$GATE_STATUS" -ne 0 ]]; then
  echo "[run_tests] 质量门禁未通过（exit=${GATE_STATUS}），详细原因见 reports/quality_gate.log 与 reports/quality_gate.json"
  exit "$GATE_STATUS"
fi

echo "[run_tests] 全量测试与质量门禁均通过；产物位置：reports/"
