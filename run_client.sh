#!/usr/bin/env bash
# 启动 FastAPI 客户端服务（默认监听 0.0.0.0:8080，可通过 CLIENT_HOST/PORT 覆盖）
set -euo pipefail
cd "$(dirname "$0")"
exec python client_server.py
