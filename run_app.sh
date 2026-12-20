#!/usr/bin/env bash
# 启动 Streamlit 聊天界面（默认通过 RESEARCH_API_URL 访问后端）
set -euo pipefail
cd "$(dirname "$0")"
# 优先使用项目虚拟环境中的 streamlit，未创建 .venv 时回退到 PATH 中的 streamlit
if [[ -x ".venv/bin/streamlit" ]]; then
  STREAMLIT=".venv/bin/streamlit"
else
  STREAMLIT="streamlit"
fi
exec "$STREAMLIT" run streamlit_app.py "$@"
