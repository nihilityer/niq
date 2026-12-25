#!/usr/bin/env bash
# 优雅停止导出：通知当前 niq 子进程退出并等待回收，已完成分片保留供下次续跑
set -uo pipefail
CTRL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$CTRL_DIR/state/runner.pid"
WORKER_FILE="$CTRL_DIR/state/worker.pid"

stopped=0
if [ -f "$PID_FILE" ]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || echo "")"
    if [ -n "$pid" ] && [ -d "/proc/$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "run_hidden.sh"; then
        kill -TERM "$pid" 2>/dev/null || true
        stopped=1
        for _ in $(seq 1 60); do
            if [ ! -d "/proc/$pid" ]; then break; fi
            sleep 0.5
        done
    fi
fi

# 兜底清理本次任务的 niq worker（按 PID 文件精确匹配）
if [ -f "$WORKER_FILE" ]; then
    wpid="$(cat "$WORKER_FILE" 2>/dev/null || echo "")"
    if [ -n "$wpid" ] && [ -d "/proc/$wpid" ] && [ "$(cat /proc/$wpid/comm 2>/dev/null)" = "niq" ]; then
        kill -TERM "$wpid" 2>/dev/null || true
    fi
fi
rm -f "$WORKER_FILE"

if [ "$stopped" -eq 1 ]; then
    echo "已停止导出（已完成分片均已保存在 NAS，可运行 start_hidden.sh 续跑）。"
else
    echo "导出当前未在运行（或已完成）。"
fi
