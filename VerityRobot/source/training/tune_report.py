"""Produce a portable report, CSV and detailed JSON for a grid search."""
import csv
from html import escape
import json
from pathlib import Path
from urllib.parse import quote


STATUS = {
    "running": "运行中", "completed": "已完成", "cancelled": "已停止", "failed": "失败",
    "ok": "通过", "pending": "等待", "oom": "显存不足",
}
CSV_FIELDS = (
    "id", "state", "epochs", "epochs_completed", "best_epoch", "batch", "effective_batch",
    "loader_batch", "imgsz", "amp_enabled", "early_stopped", "map50_95", "precision", "recall",
    "whole_board_accuracy", "board_correct", "board_total", "peak_allocated_mib",
    "peak_reserved_mib", "setup_peak_reserved_mib", "onnx_p50_ms", "onnx_p95_ms", "seconds",
    "attempts", "autobatch_probe_limit", "onnxruntime", "onnx_ir", "compatibility", "checkpoint", "onnx", "error",
)


def atomic_text(path, data, encoding="utf-8"):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(data, encoding=encoding)
    temporary.replace(path)


def write_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def percentage(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def number(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}"


def flat_row(row):
    metrics, board, gpu, latency = (row.get(name, {}) for name in ("metrics", "board", "gpu", "latency"))
    return {
        **{name: row.get(name) for name in CSV_FIELDS}, **metrics,
        "whole_board_accuracy": board.get("accuracy"), "board_correct": board.get("correct"),
        "board_total": board.get("total"), "peak_allocated_mib": gpu.get("peak_allocated_mib"),
        "peak_reserved_mib": gpu.get("peak_reserved_mib"), "setup_peak_reserved_mib": gpu.get("setup_peak_reserved_mib"),
        "onnx_p50_ms": latency.get("p50_ms"), "onnx_p95_ms": latency.get("p95_ms"),
        "attempts": len(row.get("attempts", [])), "onnxruntime": latency.get("onnxruntime"),
        "onnx_ir": row.get("onnx_contract", {}).get("ir"),
        "compatibility": (
            "原版运行时通过" if row.get("bundled_runtime_verified") else "格式与试推理通过"
        ) if row["state"] == "ok" else "—",
    }


def meters(title, unit, entries, scale, formatter):
    scale = max(scale, 1e-9)
    bars = []
    for name, value, recommended in entries:
        if value is None:
            continue
        safe_name = escape(name)
        visible = escape(formatter(value))
        css = " class='selected'" if recommended else ""
        bars.append(
            f"<div class='bar'{css}><span>{safe_name}</span>"
            f"<meter min='0' max='{scale:.8f}' value='{value:.8f}' aria-label='{safe_name} {escape(title)}'></meter>"
            f"<strong>{visible}</strong></div>"
        )
    return (
        f"<section class='panel'><h2>{escape(title)} <small>{escape(unit)}</small></h2>"
        f"{''.join(bars) if bars else '<p>暂无可比较的数据</p>'}</section>"
    )


def table_row(row, selected, root):
    data = flat_row(row)
    board = "—" if not data["board_total"] else f"{data['board_correct']}/{data['board_total']}"
    actual_batch = "—" if data["loader_batch"] is None else str(data["loader_batch"])
    batch = f"{data['batch']} → {actual_batch}"
    epochs = "—" if data["epochs_completed"] is None else f"{data['epochs_completed']}/{data['epochs']}（最佳 {data['best_epoch'] or '—'}）"
    if data["early_stopped"]:
        epochs += " · 提前停止"
    status = STATUS.get(data["state"], data["state"])
    if data["id"] == selected:
        status += " · 推荐"
    amp = {True: "开启", False: "关闭"}.get(data["amp_enabled"], "—")
    cells = [
        data["id"], status, epochs, batch, data["imgsz"], amp,
        percentage(data["map50_95"]), percentage(data["precision"]), percentage(data["recall"]), board,
        number(data["peak_reserved_mib"], 0), number(data["onnx_p50_ms"], 2),
        number(data["onnx_p95_ms"], 2), number(data["seconds"], 1),
    ]
    links = []
    if data["onnx"]:
        links.append(f"<a href='{quote(Path(data['onnx']).relative_to(root).as_posix())}'>ONNX</a>")
    if row.get("attempts"):
        logs = [
            f"<a href='{quote(Path(attempt['log']).relative_to(root).as_posix())}'>日志 {index}</a>"
            for index, attempt in enumerate(row["attempts"], 1)
        ]
        links.extend(logs)
    explanation = f"<div class='note'>{escape(str(data['error']))}</div>" if data["error"] else ""
    class_attr = " class='selected'" if data["id"] == selected else ""
    prefix = "".join(f"<td>{escape(str(value))}</td>" for value in cells)
    return f"<tr{class_attr}>{prefix}<td>{' '.join(links)}{explanation}</td></tr>"


STYLE = """
:root { color-scheme:light; --ink:#172729; --quiet:#526668; --line:#dce7e4;
  --paper:#f3f7f6; --brand:#146951; --tint:#e4f3eb; }
* { box-sizing:border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font:15px/1.55 'Microsoft YaHei UI',system-ui,sans-serif; }
main { width:min(100% - 2rem, 1380px); margin:2rem auto 4rem; }
header,.panel,.summary { padding:1.2rem 1.4rem; background:#fff; border:1px solid var(--line); border-radius:12px; }
header { border-top:4px solid var(--brand); margin-bottom:1rem; }
h1 { font-size:clamp(1.45rem, 3vw, 2.1rem); margin:0 0 .3rem; }
h2 { font-size:1.02rem; margin:0 0 .5rem; }
small,p,.note { color:var(--quiet); }
p { margin:.25rem 0 .75rem; }
.summary { background:var(--tint); margin-bottom:1rem; }
.grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1rem; margin-bottom:1rem; }
@media (max-width:810px) { .grid { grid-template-columns:1fr; } }
.bar { display:grid; grid-template-columns:minmax(8rem, 1fr) minmax(3rem, 2fr) 4.5rem;
  align-items:center; gap:.7rem; padding:.3rem .35rem; white-space:nowrap; font-variant-numeric:tabular-nums; }
meter { width:100%; height:.9rem; accent-color:var(--brand); }
.selected { background:var(--tint); }
.selected strong { color:var(--brand); }
.table-wrap { overflow-x:auto; border:1px solid var(--line); border-radius:8px; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th,td { padding:.58rem .65rem; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }
th { background:#edf2f1; font-size:.86rem; }
td .note { max-width:18rem; white-space:normal; font-size:.82rem; }
a { color:#115e54; text-decoration:underline; text-underline-offset:.14em; }
a:focus-visible, .table-wrap:focus-visible { outline:2px solid var(--brand); outline-offset:2px; }
.hash { overflow-wrap:anywhere; font: .82rem ui-monospace,monospace; }
"""


def render(report, root):
    selection = report["recommended"]
    successful = [row for row in report["trials"] if row["state"] == "ok"]
    best = next((row for row in successful if row["id"] == selection), None)
    baseline = report.get("baseline")
    counts = report.get("counts", {})
    cells = [
        "配置", "状态", "完成/上限", "候选批 → 实际批", "尺寸", "AMP", "mAP50–95", "Precision",
        "Recall", "整盘通过", "峰值显存 MiB", "P50 ms", "P95 ms", "训练秒数", "产物",
    ]
    summary = f"已通过 {len(successful)} / {len(report['trials'])} 组。"
    if best:
        board = best["board"]
        summary += (
            f" {'推荐' if report['status'] == 'completed' else '当前领先'} {escape(best['id'])}。"
            f" 整盘 {board['correct']}/{board['total']}，mAP50–95 {percentage(best['metrics']['map50_95'])}，"
            f" P50 {number(best['latency']['p50_ms'], 2)} ms。"
        )
    if report.get("error"):
        summary += f" {escape(report['error'])}"
    if baseline and baseline["state"] == "ok":
        base = baseline["board"]
        summary += (
            f" 当前默认模型整盘 {base['correct']}/{base['total']}，P50 "
            f"{number(baseline['latency']['p50_ms'], 2)} ms。"
        )
    if baseline and baseline["state"] != "ok":
        summary += f" 当前模型对照测试失败。{escape(baseline.get('error', ''))}"

    def entries(section, key, include_base=False):
        values = [(row["id"], row[section][key], row["id"] == selection) for row in successful]
        if include_base and baseline and baseline["state"] == "ok":
            values.insert(0, ("当前默认模型", baseline[section][key], False))
        return values

    def measurement(title, unit, section, key, include_base=False):
        values = entries(section, key, include_base)
        maximum = max((value for _, value, _ in values if value is not None), default=1)
        return meters(title, unit, values, maximum * 1.11, number)

    charts = "".join([
        meters("整盘识别", "%", entries("board", "accuracy", True), 1, percentage),
        meters("mAP50–95", "%", entries("metrics", "map50_95"), 1, percentage),
        measurement("ONNX 推理延迟 P50", "ms", "latency", "p50_ms", True),
        measurement("训练峰值显存", "MiB", "gpu", "peak_reserved_mib"),
    ])
    title = STATUS[report["status"]]
    rows = "".join(table_row(row, selection, root) for row in report["trials"])
    heads = "".join(f"<th scope='col'>{escape(heading)}</th>" for heading in cells)
    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Verity Robot YOLO26 寻优报告</title>
<style>{STYLE}</style>
<main>
<header><h1>YOLO26 寻优报告</h1><p>{title} · {escape(report['created'])}</p>
<p>训练 {counts.get('train', '—')} 张，检测验证 {counts.get('val', '—')} 张，整盘验证 {counts.get('full_board', '—')} 张</p></header>
<div class="summary"><h2>模型选择</h2>{summary}</div>
<div class="grid">{charts}</div>
<section class="panel"><h2>实验明细</h2>
<p><a href="experiments.csv">实验 CSV</a> · <a href="tuning-result.json">完整 JSON</a> · <a href="dataset-manifest.json">数据划分清单</a></p>
<div class="table-wrap" tabindex="0" role="region" aria-label="实验指标表，可横向滚动"><table>
<thead><tr>{heads}</tr></thead><tbody>{rows}</tbody>
</table></div>
</section>
<section class="panel" style="margin-top:1rem"><h2>测量口径</h2>
<p>整盘样本采用{escape(report.get('board_selection', '完整棋盘照片'))}。逐张比较所有标注棋子，要求类别与位置一一匹配，IoU ≥ 0.50，识别置信度沿用程序的 0.25。多检或漏检都会让该张计为失败。配置中的 <code>full_board_val</code> 可列出完整的中残局照片。</p>
<p>检测指标取最佳 PyTorch 检查点的验证结果。排行榜依次比较整盘正确率、mAP50–95、P50 延迟和训练峰值显存。另拍的新棋局可用于独立验收。</p>
<p>ONNX 延迟使用Verity Robot的 CPU 检测流程，4 次预热后对每张验证照片计时 2 次，包含图像缩放和结果处理。CSV 记录实际运行时版本。应用前，原版程序会用内置运行时再验证一张图。</p>
<p>显存为训练和验证期间 PyTorch 保留显存的峰值。训练准备阶段的峰值和 AutoBatch 的试探上限也记在 CSV 中。</p>
<p>固定种子 {report['seed']}，提前停止耐心 {report['patience']} 轮，AutoBatch 目标约占当时可用显存的 {percentage(report['auto_batch_fraction'])}。每组均从同一份 YOLO26s 初始权重开始。</p>
<div class="hash">初始权重 SHA-256 {escape(report.get('initial_sha256', '—'))}<br>
数据清单 SHA-256 {escape(report.get('data_sha256', '—'))}</div>
</section>
</main></html>"""


def save_report(report, root):
    write_json(root / "tuning-result.json", report)
    target = root / "experiments.csv"
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        rows = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        rows.writeheader()
        rows.writerows(flat_row(row) for row in report["trials"])
    temporary.replace(target)
    atomic_text(root / "report.html", render(report, root))

