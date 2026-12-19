#!/usr/bin/env bash
# 启动 ArXiv MCP 服务（默认监听 0.0.0.0:8000，可通过 ARXIV_SERVER_HOST/PORT 覆盖）
set -euo pipefail
cd "$(dirname "$0")"
exec python arxiv_server.py
