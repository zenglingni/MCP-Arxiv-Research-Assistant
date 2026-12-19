#!/usr/bin/env bash
# 启动 DocLing MCP 服务（默认监听 0.0.0.0:8001，可通过 DOCLING_SERVER_HOST/PORT 覆盖）
set -euo pipefail
cd "$(dirname "$0")"
exec python docling_server.py
