#!/usr/bin/env bash
# 启动 ArXiv MCP 服务（默认监听 0.0.0.0:8000，可通过 ARXIV_SERVER_HOST/PORT 覆盖）
set -euo pipefail
cd "$(dirname "$0")"
# 优先使用项目虚拟环境中的解释器，未创建 .venv 时回退到系统 python3
if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi
exec "$PY" src/arxiv_server.py "$@"
