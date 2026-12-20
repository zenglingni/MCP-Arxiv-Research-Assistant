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
# 源码统一位于 src/ 目录，显式加入 PYTHONPATH 保证可导入同目录的 message_actions 等模块
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$STREAMLIT" run src/streamlit_app.py "$@"
