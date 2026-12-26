#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实时进度面板：查看 NAS 上 INT6 hidden 导出进度（纯标准库）。

用法：
  python3 progress.py              # 打印一次当前进度
  python3 progress.py --watch      # 每 15 秒自动刷新面板（Ctrl+C 只退出监控，不影响后台导出）
  python3 progress.py --interval 5 --watch
"""
import argparse
import json
import math
import os
import shutil
import socket
import time
from pathlib import Path

STAGES = [
    (1, "第一阶段：评测集 (val/calibration/test)", "v1_canonical_eval", 9183),
    (2, "第二阶段：训练集全量 (train)", "v1_canonical_train", 37004),
    (3, "第三阶段：扩容新增文本", "expanded_ext_train", 20000),
]
SHARD_SIZE = 128
TOTAL_TARGET = sum(s[3] for s in STAGES)

_SELF_DIR = Path(__file__).resolve().parent
DEFAULT_NAS = os.environ.get("NIQ_NAS_DIR") or (str(_SELF_DIR.parent) if _SELF_DIR.name == "control" else "")


def pid_alive_with(pid, needle):
    if pid is None:
        return False
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace")
        return needle in cmd
    except Exception:
        return False


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def scan_stage(nas: Path, dir_name: str, target: int):
    d = nas / "int6_hidden" / dir_name
    counts = {}
    mtimes = []
    if not d.is_dir():
        return 0, 0, [], 0
    try:
        names = set(os.listdir(d))
    except OSError:
        return 0, 0, [], 0
    for name in names:
        if not (name.startswith("shard_") and name.endswith(".json")):
            continue
        stem = name[:-5]
        if f"{stem}.bin" not in names:
            continue
        try:
            idx = int(stem.split("_")[1])
        except (ValueError, IndexError):
            continue
        rows = min(SHARD_SIZE, target - idx * SHARD_SIZE)
        if rows <= 0:
            continue
        try:
            mt = (d / name).stat().st_mtime
        except OSError:
            continue
        mtimes.append(mt)
        counts[idx] = rows
    done_rows = sum(counts.values())
    return len(counts), done_rows, mtimes, target


def bar(pct, width=28):
    filled = int(round(width * pct / 100.0))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def fmt_dur(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        return "估算中"
    s = int(round(seconds))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if h > 0:
        return f"{h}小时{m:02d}分"
    if m > 0:
        return f"{m}分{s:02d}秒"
    return f"{s}秒"


def render(nas: Path):
    now = time.time()
    lines = []
    title = "SystemOne 本机 A770 INT6 hidden 导出进度"
    width = min(max(shutil.get_terminal_size((96, 24)).columns - 2, 70), 110)
    lines.append("=" * width)
    lines.append(f"{title}    刷新时间 {time.strftime('%H:%M:%S')}")
    lines.append("=" * width)

    ctrl_state = nas / "control" / "state"
    runner_pid = None
    worker_pid = None
    try:
        if (ctrl_state / "runner.pid").is_file():
            runner_pid = int((ctrl_state / "runner.pid").read_text().strip())
        if (ctrl_state / "worker.pid").is_file():
            worker_pid = int((ctrl_state / "worker.pid").read_text().strip())
    except (ValueError, OSError):
        pass

    runner_ok = pid_alive_with(runner_pid, "run_hidden.sh")
    worker_ok = False
    if worker_pid and Path(f"/proc/{worker_pid}").exists():
        try:
            worker_ok = (Path(f"/proc/{worker_pid}/comm").read_text().strip() == "niq")
        except OSError:
            worker_ok = False

    st_status, st_stage, st_label = "未知", 0, ""
    state_file = ctrl_state / "state.json"
    if state_file.is_file():
        try:
            st = json.loads(state_file.read_text(encoding="utf-8"))
            st_status = st.get("status", "未知")
            st_stage = int(st.get("stage", 0))
            st_label = st.get("label", "")
        except Exception:
            pass

    if st_status == "done" and not runner_ok:
        run_desc = "全部完成"
    elif runner_ok and worker_ok:
        run_desc = f"运行中 (runner PID={runner_pid}, worker PID={worker_pid})"
    elif runner_ok:
        run_desc = f"启动/切换阶段中 (runner PID={runner_pid})"
    else:
        run_desc = f"已停止 / 未运行 (上次状态: {st_status} — 可随时 start_hidden.sh 续跑)"

    s8091 = "运行中" if port_open(8091) else "已关闭"
    lines.append(f"后台状态: {run_desc}")
    lines.append(f"8091 服务: {s8091}    挂载路径: {nas}")
    lines.append("-" * width)

    total_done = 0
    cur_stage_row = None
    for idx, (num, label, dname, target) in enumerate(STAGES):
        shards, rows, mts, tgt = scan_stage(nas, dname, target)
        total_done += rows
        pct = 100.0 * rows / target if target else 100.0
        tag = ""
        if st_stage == num and runner_ok:
            tag = "  <== 当前阶段"
        lines.append(f"[阶段 {num}] {label}  {tag}")
        lines.append(f"  [{bar(pct)}] {pct:5.1f}%  {rows:,} / {target:,} 条 ({shards} 分片)")
        if rows < target and mts and (runner_ok or time.time() - max(mts) < 600):
            recent = sorted(mts)[-8:]
            if len(recent) >= 2:
                dt = recent[-1] - recent[0]
                rate = SHARD_SIZE * (len(recent) - 1) / dt if dt > 1 else 0.0
            else:
                rate = 0.0
            if rate > 0.05:
                eta_s = (target - rows) / rate
                eta_clock = time.strftime("%H:%M", time.localtime(now + eta_s))
                lines.append(f"  速率 ~{rate:.3f} 条/秒，本阶段剩余 ~{fmt_dur(eta_s)}（预计 {eta_clock} 完成）")
                cur_stage_row = (target - rows, rate)
        lines.append("")

    total_pct = 100.0 * total_done / TOTAL_TARGET
    lines.append(f"总进度: [{bar(total_pct, 32)}] {total_pct:5.1f}%  ({total_done:,} / {TOTAL_TARGET:,} 条)")
    if cur_stage_row and runner_ok and total_done < TOTAL_TARGET:
        rate = cur_stage_row[1]
        total_rem_rows = TOTAL_TARGET - total_done
        eta_s = total_rem_rows / rate
        lines.append(f"按当前阶段速率粗估剩余全部时间: ~{fmt_dur(eta_s)}（预计 {time.strftime('%m-%d %H:%M', time.localtime(now + eta_s))} 完成，后续纯文本/路由比例不同速率会变）")

    summary_log = nas / "reports" / "runner_summary.log"
    if summary_log.is_file():
        try:
            sl = summary_log.read_text(encoding="utf-8", errors="replace").splitlines()[-4:]
            lines.append("-" * width)
            lines.append("最近阶段事件:")
            lines.extend("  " + x[:105] for x in sl)
        except OSError:
            pass
    lines.append("-" * width)
    lines.append(f"暂停: bash {nas}/control/stop_hidden.sh")
    lines.append(f"继续: bash {nas}/control/start_hidden.sh")
    lines.append("停止本监控窗口请按 Ctrl+C（不影响后台导出任务）")
    lines.append("=" * width)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nas", default=DEFAULT_NAS, help="NAS 数据根目录（或设环境变量 NIQ_NAS_DIR）")
    ap.add_argument("--watch", action="store_true", help="循环自动刷新显示")
    ap.add_argument("--interval", type=float, default=15.0, help="刷新间隔秒数（默认 15）")
    args = ap.parse_args()
    if not args.nas:
        ap.error("请通过 --nas 或环境变量 NIQ_NAS_DIR 指定 NAS 目录")
    nas = Path(args.nas)
    if not args.watch:
        print(render(nas))
        return
    try:
        while True:
            out = render(nas)
            print("\x1b[2J\x1b[H" + out, flush=True)
            time.sleep(max(3.0, args.interval))
    except KeyboardInterrupt:
        print("\n已退出监控面板（后台导出不受影响）。")


if __name__ == "__main__":
    main()
