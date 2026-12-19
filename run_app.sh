#!/usr/bin/env bash
# 启动 Streamlit 聊天界面（默认通过 RESEARCH_API_URL 访问后端）
set -euo pipefail
cd "$(dirname "$0")"
exec streamlit run streamlit_app.py
