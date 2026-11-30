#!/usr/bin/env python3
"""R4 原始数据入库：把 combine_bandwidth.csv 收进 PUB_TEST 并做完整性校验。

用法（拿到文件后，在 PUB_TEST 根目录执行）：

    python data/DeepEP_CLOS/scripts/r4_ingest.py <源文件路径>

    # 从集群直接拉（需要能 ssh 到 .4/.5/.9/.10 之一，且容器内路径可见）
    python data/DeepEP_CLOS/scripts/r4_ingest.py --ssh 30.104.128.4

做的事，按顺序：

1. 复制到 `round4_raw/combine_bandwidth_<sha8>.csv`（sha 前 8 位命名，避免重名覆盖）；
2. 逐字节校验：大小 / sha256 / 行数 / 换行符（CRLF 与 LF 都记录，不做转换）；
3. 结构校验：表头、列名、行数、缺值率；
4. **关键列检测**：`payload_max_rows` / `wqe_fast` / `self_copy` / `huge_pages` /
   `notify_us` / `reduce_us` / `logical_bytes`（或 `rows`）——这几列决定
   `R4数据分析_20261130.md` §3.4 的归因能否从「待证实」升级为「已证实」；
5. 复算 `GBps = bytes / comm_us / 1e3`，容差 0.5%，逐行给残差；
6. 生成 `round4_raw/combine_bandwidth_manifest.json`（含以上全部结果 + 取数来源 + 时间）；
7. 打印一份可直接粘进 `R4环境配置核查_20261130.md` §A4 的 Markdown 表。

**只读**：除写入 `round4_raw/` 与 manifest 外，不改任何文件。集群侧只用 `cat`/`scp`，
不执行被测代码、不占卡。
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # data/DeepEP_CLOS
RAW = ROOT / "round4_raw"
# 原文给的远端路径（容器内）。逐字保留，含疑似笔误 2021127。
REMOTE_DIR = ("/data2/deepep_ep64_notify_2021127_2012/"
              "deepep_ep128_full_matrix_20261128_073617/"
              "ep64_t816k_h2816_6144_7168_alv32_52bdfb7_20261130_b2281809")
REMOTE_FILE = REMOTE_DIR + "/combine_bandwidth.csv"

# 上游 rank_sweep.write_summary 的列名（1128 那批 CSV 就来自它）
SWEEP_COLS = ["EP", "T", "H", "aiv", "operator", "config", "P", "W", "Q", "visit",
              "sender_cores", "reduce_cores", "payload_max_rows", "combine_wqe_fast",
              "GBps_per_rank", "precision", "winner"]
# 我们关心的「实际配置」候选列名（大小写/下划线容错）
CONFIG_KEYS = {
    "payload_max_rows": ["payload_max_rows", "payload_rows", "combine_payload_max_rows"],
    "wqe_fast": ["combine_wqe_fast", "wqe_fast"],
    "self_copy": ["self_copy", "combine_self_copy"],
    "huge_pages": ["huge_pages", "use_1g_huge_pages"],
    # 2026-11-30 追加：expand 是我们与 1128/基线之间唯一没控制住的变量
    # （1128 的 rank_sweep.py 明写 do_expand=False，我方 R3 bench 是 expand=1）
    "expand": ["expand", "do_expand", "expanded"],
    "notify_us": ["notify_mean_us", "notify_us", "notify_p50_us"],
    "reduce_us": ["reduce_mean_us", "reduce_us"],
    "comm_us": ["comm_mean_us", "comm_us", "comm_kernel_us"],
    "bytes": ["logical_BF16_bytes_per_rank", "logical_bytes", "bytes", "payload_bytes"],
    "rows": ["official_logical_rows", "rows", "recv_rows", "payload_rows"],
    "samples": ["samples", "sample_count", "n"],
    "gbps": ["GBps_per_rank", "GBps", "gbps"],
    "fused_layout_notify": ["fused_layout_notify", "layout_notify_fused"],
    "num_sms": ["aiv", "num_sms", "comm_cores"],
    "reduce_sms": ["reduce_cores", "reduce_num_sms", "reduce_sms"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_col(header, names):
    low = {h.lower().strip(): h for h in header}
    for name in names:
        if name.lower() in low:
            return low[name.lower()]
    return None


def fetch_via_ssh(host: str, port: int, container: str | None) -> Path:
    """从集群拉一份到本地临时文件，返回路径。只用 cat，不执行被测代码。"""
    target = host
    cmd = (["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "root@" + target] if container is None else
           ["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "root@" + target, "docker", "exec", container, "cat", REMOTE_FILE])
    tmp = Path(os.environ.get("TEMP", "/tmp")) / "combine_bandwidth.remote.csv"
    with tmp.open("wb") as out:
        p = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE)
    if p.returncode != 0 or tmp.stat().st_size == 0:
        raise SystemExit("ssh 取数失败（rc=%s）: %s\n远端路径: %s"
                         % (p.returncode, p.stderr.decode("utf-8", "replace")[:400], REMOTE_FILE))
    return tmp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="本地 combine_bandwidth.csv 路径")
    ap.add_argument("--ssh", help="从该主机取数（如 30.104.128.4）")
    ap.add_argument("--port", type=int, default=56000)
    ap.add_argument("--container", help="容器名；不传则直接在宿主机路径取")
    ap.add_argument("--no-copy", action="store_true", help="只校验，不入库")
    args = ap.parse_args(argv)

    if args.ssh:
        src = fetch_via_ssh(args.ssh, args.port, args.container)
        origin = "ssh:%s:%s" % (args.ssh, REMOTE_FILE)
    elif args.source:
        src = Path(args.source)
        origin = "local:" + str(src.resolve())
    else:
        ap.error("需要 <source> 或 --ssh <host>")
    if not src.exists():
        raise SystemExit("文件不存在: %s" % src)

    digest = sha256(src)
    raw_bytes = src.read_bytes()
    text = raw_bytes.decode("utf-8-sig", "replace")
    crlf = raw_bytes.count(b"\r\n")
    lf = raw_bytes.count(b"\n")
    rows = list(csv.DictReader(io.StringIO(text)))
    header = list(rows[0].keys()) if rows else []

    report = {
        "ingested_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "origin": origin,
        "remote_path_as_written": REMOTE_FILE,
        "size": len(raw_bytes),
        "sha256": digest,
        "line_endings": {"crlf": crlf, "lf": lf},
        "data_rows": len(rows),
        "columns": header,
        "missing": {},
        "recompute": [],
        "warnings": [],
    }

    # 1) 关键列检测
    found = {}
    for key, names in CONFIG_KEYS.items():
        col = find_col(header, names)
        found[key] = col
        if col is None:
            report["missing"][key] = "缺列（候选名: %s）" % "/".join(names)
    report["column_roles"] = found

    # 2) 缺值率
    for col in header:
        empty = sum(1 for r in rows if not (r.get(col) or "").strip())
        if empty:
            report["missing"][col] = "%d/%d 空" % (empty, len(rows))

    # 3) 复算带宽
    gcol, tcol, bcol, rcol = found["gbps"], found["comm_us"], found["bytes"], found["rows"]
    if gcol and tcol and (bcol or rcol):
        for i, r in enumerate(rows, 1):
            try:
                gbps = float(r[gcol])
                comm = float(r[tcol])
                if bcol:
                    by = float(r[bcol])
                else:
                    hid = find_col(header, ["hidden", "H"])
                    by = float(r[rcol]) * float(r[hid]) * 2
                calc = by / comm / 1e3 if comm else None
                d = None if calc is None else (calc / gbps - 1) * 100
                report["recompute"].append({
                    "row": i,
                    "key": {k: r.get(k) for k in ("T", "H", "aiv", "operator") if k in r},
                    "gbps": gbps, "calc": None if calc is None else round(calc, 4),
                    "delta_pct": None if d is None else round(d, 4),
                })
            except (TypeError, ValueError, KeyError) as exc:
                report["recompute"].append({"row": i, "error": str(exc)})
        worst = max((abs(x["delta_pct"]) for x in report["recompute"]
                     if x.get("delta_pct") is not None), default=None)
        report["recompute_worst_abs_pct"] = worst
        if worst is not None and worst > 0.5:
            report["warnings"].append("复算残差最大 %.3f%% > 0.5%%" % worst)
    else:
        report["warnings"].append("缺 %s，无法独立复算" %
                                  ", ".join(k for k in ("gbps", "comm_us", "bytes/rows") if not found.get(k)))

    # 4) 采样数与单调性提示
    scol = found["samples"]
    if scol:
        vals = sorted({(r.get(scol) or "").strip() for r in rows})
        report["samples_values"] = vals
        if "30" not in vals:
            report["warnings"].append("samples 未出现 30（正文称每组 30 次）")

    # 5) 入库
    dest = RAW / ("combine_bandwidth_%s.csv" % digest[:8])
    if not args.no_copy:
        RAW.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
        report["stored_as"] = str(dest.relative_to(ROOT.parent.parent))
        (RAW / "combine_bandwidth_manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6) 打印可粘进核查表的片段
    print("=" * 78)
    print("sha256   :", digest)
    print("size     :", len(raw_bytes), "bytes |", len(rows), "行 |", len(header), "列")
    print("换行     : CRLF=%d LF=%d" % (crlf, lf))
    print("来源     :", origin)
    print("入库     :", report.get("stored_as", "(仅校验，未入库)"))
    print("-" * 78)
    print("| 参数 | 结论 | 证据（列名） |")
    print("|---|---|---|")
    for key in ("num_sms", "reduce_sms", "fused_layout_notify", "payload_max_rows",
                "wqe_fast", "self_copy", "huge_pages", "expand", "notify_us", "reduce_us"):
        col = found.get(key)
        if col is None:
            print("| %s | **未提供** | — |" % key)
            continue
        vals = sorted({(r.get(col) or "").strip() for r in rows})
        show = ",".join(vals[:6]) + ("…" if len(vals) > 6 else "")
        print("| %s | `%s` | `%s` |" % (key, show, col))
    print("-" * 78)
    # expand 单独提示：决定与 1128/基线是否同布局
    exp_col = found.get("expand")
    if exp_col:
        exp_vals = {(r.get(exp_col) or "").strip() for r in rows}
        report["expand_values"] = sorted(exp_vals)
        if exp_vals <= {"1", "true", "True"}:
            report["warnings"].append(
                "本批 expand=1；1128 的 rank_sweep.py 是 do_expand=False（expand=0）"
                "⇒ 与 1128/基线的对比混入了布局变量，归因需打折扣")
        elif exp_vals <= {"0", "false", "False"}:
            report["warnings"].append("本批 expand=0（rank 去重布局），与 R3/1125/基线不是同一布局")
    else:
        report["warnings"].append("无 expand 列 ⇒ 无法确认布局，与 1128（do_expand=False）可能不同源")
    if report["warnings"]:
        print("⚠ 警告:")
        for w in report["warnings"]:
            print("   -", w)
    else:
        print("✓ 结构与复算均通过")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
