#!/usr/bin/env bash
# 启动或续跑 hidden 导出（幂等：已在运行时直接提示，不重复启动）
set -uo pipefail
CTRL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${NIQ_REPO:-}" ]; then
    REPO="$NIQ_REPO"
else
    REPO="$(cd "$CTRL_DIR/../../.." 2>/dev/null && pwd || true)"
fi
if [ ! -d "$REPO/apps/iq" ]; then
    echo "请设置 NIQ_REPO 环境变量指向 niq 仓库根目录" >&2
    exit 1
fi
RUN_SH="$CTRL_DIR/run_hidden.sh"
PID_FILE="$CTRL_DIR/state/runner.pid"

mkdir -p "$CTRL_DIR/state"

if [ -f "$PID_FILE" ]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || echo "")"
    if [ -n "$pid" ] && [ -d "/proc/$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "run_hidden.sh"; then
        echo "已在运行中 (PID=$pid)，无需重复启动。查看进度：python3 $(dirname "$CTRL_DIR")/progress.py --watch"
        exit 0
    fi
fi

# 确保本机 release 二进制存在
if [ ! -x "$REPO/target/release/niq" ]; then
    (cd "$REPO" && cargo build --release --workspace)
fi

# 脱离当前终端与调用会话运行，关闭聊天窗口不影响导出
setsid nohup bash "$RUN_SH" >> "$CTRL_DIR/state/runner.out" 2>&1 < /dev/null &
sleep 2
if [ -f "$PID_FILE" ]; then
    pid="$(cat "$PID_FILE")"
    echo "已启动续跑 (runner PID=$pid)，日志: $(dirname "$CTRL_DIR")/reports/"
else
    echo "启动失败，请查看 $CTRL_DIR/state/runner.out"
    exit 1
fi
echo "实时进度: python3 $(dirname "$CTRL_DIR")/progress.py --watch"
