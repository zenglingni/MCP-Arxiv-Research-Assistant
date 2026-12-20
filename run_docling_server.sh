#!/usr/bin/env bash
# 启动 DocLing MCP 服务（默认监听 0.0.0.0:8001，可通过 DOCLING_SERVER_HOST/PORT 覆盖）
# 服务启动时自动加载 .env，使 DOCLING_ALLOWED_HOSTS / HF_ENDPOINT 等配置生效；
# 首次解析 PDF 会从 HuggingFace 下载约 505 MB 模型并缓存到 ~/.cache/huggingface。
set -euo pipefail
cd "$(dirname "$0")"
# 优先使用项目虚拟环境中的解释器，未创建 .venv 时回退到系统 python3
if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi
exec "$PY" src/docling_server.py "$@"
