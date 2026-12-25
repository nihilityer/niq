#!/usr/bin/env bash
# 受控顺序导出 INT6 hidden 到 NAS（断点续传、信号优雅停机）
set -uo pipefail

CTRL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAS_DIR="$(dirname "$CTRL_DIR")"
STATE_DIR="$CTRL_DIR/state"
LOG_DIR="$NAS_DIR/reports"
mkdir -p "$STATE_DIR" "$LOG_DIR"

if [ -n "${NIQ_REPO:-}" ]; then
    REPO="$NIQ_REPO"
else
    REPO="$(cd "$CTRL_DIR/../../.." 2>/dev/null && pwd || true)"
fi
if [ ! -d "$REPO/apps/iq" ]; then
    echo "请设置 NIQ_REPO 环境变量指向 niq 仓库根目录" >&2
    exit 1
fi
NIQ="$REPO/target/release/niq"
MODEL="${NIQ_MODEL:-$REPO/models/qwen4-35b-a3b}"
STATE_JSON="$STATE_DIR/state.json"
PID_FILE="$STATE_DIR/runner.pid"
WORKER_FILE="$STATE_DIR/worker.pid"
CHILD_PID=""

export RUST_LOG="warn,nihility_iq=info,nihility_iq_engine=warn"

if [ -f "$PID_FILE" ]; then
    old_pid="$(cat "$PID_FILE" 2>/dev/null || echo "")"
    if [ -n "$old_pid" ] && [ -d "/proc/$old_pid" ] && [ "$old_pid" != "$$" ]; then
        if tr '\0' ' ' < "/proc/$old_pid/cmdline" 2>/dev/null | grep -q "run_hidden.sh"; then
            echo "runner already running at pid $old_pid, exit"
            exit 0
        fi
    fi
fi
echo "$$" > "$PID_FILE"

write_state() {
    local status="$1" stage="$2" label="$3"
    local tmp="$STATE_JSON.tmp"
    printf '{"status":"%s","stage":%s,"label":"%s","updated_epoch":%s}\n' \
        "$status" "$stage" "$label" "$(date +%s)" > "$tmp"
    mv -f "$tmp" "$STATE_JSON"
}

cleanup_stop() {
    if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    write_state "stopped" "${CUR_STAGE:-0}" "手动停止，已完成分片已保留可续跑"
    rm -f "$WORKER_FILE" "$PID_FILE"
    exit 0
}
trap cleanup_stop TERM INT

# 清理中断遗留的未提交临时分片
for sub in v1_canonical_eval v1_canonical_train expanded_ext_train; do
    if [ -d "$NAS_DIR/int6_hidden/$sub" ]; then
        rm -f "$NAS_DIR/int6_hidden/$sub/"*.tmp
    fi
done

run_stage() {
    local num="$1" label="$2" pack="$3" split="$4" out_dir="$5" target="$6"
    CUR_STAGE="$num"
    mkdir -p "$out_dir"
    write_state "running" "$num" "$label"
    echo "=== Stage $num ($label) started at $(date) target=$target ===" >> "$LOG_DIR/runner_summary.log"
    "$NIQ" decision -m "$MODEL" --pack "$pack" --split "$split" \
        --shard-size 128 --max-batch 4 --ctx 16384 --kv-cache-gb 0 \
        --dump-hidden "$out_dir" >> "$LOG_DIR/stage${num}.log" 2>&1 &
    CHILD_PID=$!
    echo "$CHILD_PID" > "$WORKER_FILE"
    local rc=0
    wait "$CHILD_PID" || rc=$?
    CHILD_PID=""
    rm -f "$WORKER_FILE"
    if [ "$rc" -ne 0 ]; then
        write_state "error" "$num" "$label 子进程退出码 $rc，可重新 start 续跑"
        echo "=== Stage $num FAILED rc=$rc at $(date) ===" >> "$LOG_DIR/runner_summary.log"
        exit "$rc"
    fi
    # 严格核对落盘行数等于目标数后才进入下一阶段
    if ! python3 - "$out_dir" "$target" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
target = int(sys.argv[2])
js = sorted(d.glob("shard_*.json"))
rows = 0
ids = set()
for p in js:
    ids_list = json.loads(p.read_text(encoding="utf-8"))["sample_ids"]
    rows += len(ids_list)
    ids.update(ids_list)
assert rows == target and len(ids) == target, f"{d}: rows={rows} unique={len(ids)} expected={target}"
print(f"verified {d.name}: {len(js)} shards, {rows} unique rows")
PY
    then
        write_state "error" "$num" "$label 分片行数校验失败"
        exit 1
    fi
    echo "=== Stage $num OK ($(date)) verified $target rows ===" >> "$LOG_DIR/runner_summary.log"
}

V1_PACK="$NAS_DIR/dataset/systemone_multimodal_v1"
EXP_PACK="$NAS_DIR/collected_data/systemone_expanded"

run_stage 1 "v1 评测集 (val/calibration/test)" "$V1_PACK" "val,calibration,test" "$NAS_DIR/int6_hidden/v1_canonical_eval" 9183
run_stage 2 "v1 训练集全量 (train 37004)" "$V1_PACK" "train" "$NAS_DIR/int6_hidden/v1_canonical_train" 37004
run_stage 3 "扩容新增文本 (20000)" "$EXP_PACK" "train_ext_only" "$NAS_DIR/int6_hidden/expanded_ext_train" 20000

write_state "done" 3 "全部三阶段 INT6 hidden 导出完成"
rm -f "$PID_FILE"
echo "ALL STAGES DONE at $(date)" >> "$LOG_DIR/runner_summary.log"
