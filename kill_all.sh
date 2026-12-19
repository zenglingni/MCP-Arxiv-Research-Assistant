#!/usr/bin/env bash
# 停止本地开发启动的全部服务（按端口查找监听进程，未找到时安全跳过）
set -uo pipefail

for port in 8501 8080 8001 8000; do
  pids="$(lsof -ti "tcp:${port}" -sTCP:LISTEN 2>/dev/null || true)"
  if [ -n "${pids}" ]; then
    echo "Killing process(es) listening on port ${port}: ${pids}"
    # 优先优雅退出，失败时再强制终止
    kill ${pids} 2>/dev/null || kill -9 ${pids} 2>/dev/null || true
  fi
done
