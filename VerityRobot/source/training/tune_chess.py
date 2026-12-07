"""Run a sequential YOLO26 grid search on one GPU."""
import argparse
from collections import Counter
from datetime import datetime
from itertools import product
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from uuid import uuid4

import yaml

from train_chess import CLASS_NAMES, ROOT, dataset_path, exclusive_training, default_experiment_data
from tune_report import save_report, write_json


EVENT = "VERITY_ROBOT_TUNE_PROGRESS "
RESULT = "VERITY_ROBOT_TUNE_RESULT "
EPOCH = "VERITY_ROBOT_TUNE_EPOCH "
IMAGE_SUFFIXES = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".heic", ".pfm"}
OPENING_PIECES = dict(zip(range(2, 16), (2, 2, 2, 2, 1, 2, 5) * 2))
AUTO_BATCH = 0.50
SEED = 0


class SearchStopped(Exception):
    pass


def emit(prefix, **data):
    print(prefix + json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_numbers(value, minimum, maximum, *, step=1, auto=False):
    values = []
    for token in re.split(r"[,，\s]+", value.strip()):
        if auto and token.lower() in {"auto", "自动"}:
            item = "auto"
        elif token.isdecimal() and minimum <= int(token) <= maximum and int(token) % step == 0:
            item = int(token)
        else:
            raise ValueError(f"候选值 {token!r} 超出范围 {minimum}–{maximum}，步长约束 {step}。")
        if item not in values:
            values.append(item)
    return values


def image_paths(value, root):
    """Resolve directory, image, and YOLO image list entries."""
    roots = value if isinstance(value, list) else [value]
    paths = set()
    for entry in roots:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("train 和 val 需要填写有效的图片路径。")
        path = (root / entry).resolve()
        if path.is_dir():
            paths.update(p.resolve() for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    paths.add((path.parent / line.strip()).resolve())
        else:
            paths.add(path)
    if not paths or any(not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES for p in paths):
        raise ValueError(f"数据划分无可用图片，或包含不存在的图片。数据集根目录 {root}")
    return sorted(paths)


def labels_for(image):
    parts = list(image.parts)
    for index in range(len(parts) - 2, 0, -1):
        if parts[index].lower() == "images":
            parts[index] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_labels(path):
    """Read detection labels and keep the exact class order the app expects."""
    if not path.is_file():
        return []
    parsed = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            kind, x, y, w, h = map(float, line.split())
            if (not math.isfinite(kind) or not kind.is_integer() or not 0 <= kind < len(CLASS_NAMES)
                    or not all(0 <= number <= 1 for number in (x, y, w, h)) or w <= 0 or h <= 0):
                raise ValueError
        except ValueError:
            raise ValueError(f"{path.name} 第 {line_no} 行需要合法的 YOLO 检测标签。") from None
        parsed.append((int(kind), x, y, w, h))
    return parsed


def snapshot(data, initial, work, check_stop):
    config = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    base = config.get("path") or "."
    if not isinstance(base, str):
        raise ValueError("数据集 path 需要是目录路径。")
    source = (data.parent / base).resolve()
    explicit = config.get("full_board_val")
    if explicit is not None and (
        not isinstance(explicit, list) or any(not isinstance(path, str) for path in explicit)
    ):
        raise ValueError("full_board_val 需要填写完整棋盘照片的路径列表。")
    full_images = None if explicit is None else {(source / path).resolve() for path in explicit}
    records = {"train": [], "val": []}
    hashes = set()
    selected = set()
    for split, records_for_split in records.items():
        images = work / "images" / split
        labels = work / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index, image in enumerate(image_paths(config[split], source), 1):
            check_stop()
            label = labels_for(image)
            rows = read_labels(label)
            pieces = Counter(kind for kind, *_ in rows if 2 <= kind < 16)
            frozen = images / f"{index:05d}{image.suffix.lower()}"
            shutil.copyfile(image, frozen)
            image_hash = sha256(frozen)
            if split == "train":
                hashes.add(image_hash)
            elif image_hash in hashes:
                raise ValueError(f"训练集和验证集存在相同照片 {image.name}，请在原数据集里核对划分。")
            frozen_label = labels / (frozen.stem + ".txt")
            frozen_label.write_text("".join(" ".join(map(str, row)) + "\n" for row in rows), encoding="utf-8")
            full = split == "val" and (
                pieces == OPENING_PIECES if full_images is None else image in full_images
            )
            if full:
                if not pieces:
                    raise ValueError(f"完整棋盘照片缺少棋子标注 {image.name}")
                selected.add(image)
            records_for_split.append({
                "original_image": str(image), "original_label": str(label),
                "file": str(frozen.relative_to(work).as_posix()), "image_sha256": image_hash,
                "label_sha256": sha256(frozen_label), "boxes": len(rows), "full_board": full,
            })
        if not any(record["boxes"] for record in records_for_split):
            raise ValueError(f"{split} 数据划分里没有可用的目标标注。")
    if full_images is not None and selected != full_images:
        missing = sorted(full_images - selected)[0]
        raise ValueError(f"完整棋盘照片未在固定验证集里找到 {missing}")
    frozen_config = work / "data.yaml"
    frozen_config.write_text(yaml.safe_dump({
        "path": work.as_posix(), "train": "images/train", "val": "images/val",
        "nc": len(CLASS_NAMES), "names": list(CLASS_NAMES),
    }, sort_keys=False), encoding="utf-8")
    frozen_initial = work / "yolo26s.pt"
    shutil.copyfile(initial, frozen_initial)
    return frozen_config, frozen_initial, records


def relay_logs(worker, messages):
    with worker.stdout:
        for line in worker.stdout:
            messages.put(line)


def execute_worker(spec, work_dir, status, check_stop):
    work_dir.mkdir()
    job = work_dir / "job.json"
    write_json(job, spec)
    command = [sys.executable, "-B", "-u", str(ROOT / "tune_trial.py"), str(job)]
    check_stop()
    with (work_dir / "worker.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=str(work_dir), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as worker:
            messages = Queue()
            reader = Thread(target=relay_logs, args=(worker, messages), daemon=True)
            reader.start()
            try:
                while reader.is_alive() or not messages.empty():
                    check_stop()
                    try:
                        line = messages.get(timeout=0.20)
                    except Empty:
                        continue
                    log.write(line)
                    if line.startswith(EPOCH):
                        event = json.loads(line[len(EPOCH):])
                        emit(EVENT, **status, **event)
                code = worker.wait()
            except BaseException:
                if worker.poll() is None:
                    if os.name == "nt":
                        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
                        try:
                            subprocess.run(
                                [str(taskkill), "/PID", str(worker.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=5,
                            )
                        except subprocess.TimeoutExpired:
                            pass
                    if worker.poll() is None:
                        worker.terminate()
                    worker.wait(timeout=5)
                reader.join(timeout=2)
                raise
    result_file = work_dir / "outcome.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if code == 0 or result["state"] != "ok":
            return result
    return {"state": "failed", "error": f"训练进程退出（{code}），详情见 worker.log。"}


def run_trial(report, row, spec, output, index, check_stop):
    trial_dir = output / row["id"]
    trial_dir.mkdir()
    batch = AUTO_BATCH if row["batch"] == "auto" else row["batch"]
    while True:
        check_stop()
        attempt = len(row["attempts"]) + 1
        location = trial_dir / f"attempt-{attempt}"
        status = {
            "trial": index, "total": len(report["trials"]),
            "message": f"第 {index}/{len(report['trials'])} 组 · {row['imgsz']} 像素 · 批 {batch if batch >= 1 else 'AutoBatch'}",
        }
        row["state"] = "running"
        emit(EVENT, **status)
        result = execute_worker(
            dict(spec, epochs=row["epochs"], imgsz=row["imgsz"], batch=batch),
            location, status, check_stop,
        )
        row["attempts"].append({
            "batch": batch, "state": result["state"], "effective_batch": result.get("effective_batch"),
            "error": result.get("error"), "log": str(location / "worker.log"),
        })
        if result["state"] != "oom":
            row.update(result)
            return
        actual = result.get("effective_batch")
        # A native batch change is rerun from the original checkpoint in a fresh process.
        smaller = result.get("retry_batch") or max(1, (actual or (int(batch) if batch >= 1 else 8)) // 2)
        if batch == 1 or actual == 1 or (batch >= 1 and smaller >= batch):
            row.update(result)
            return
        print(f"第 {index} 组显存不足，批大小降到 {smaller}，从固定初始权重重试。", flush=True)
        batch = smaller


def best_trial(rows):
    def rank(row):
        board = row["board"]["accuracy"]
        return (
            board if board is not None else -1,
            row["metrics"]["map50_95"],
            -row["latency"]["p50_ms"],
            -row["gpu"]["peak_reserved_mib"],
        )
    return max((row for row in rows if row["state"] == "ok"), key=rank, default=None)


def search(args, data, root):
    epochs = csv_numbers(args.epochs, 1, 300)
    batches = csv_numbers(args.batches, 1, 32, auto=True)
    sizes = csv_numbers(args.sizes, 320, 1280, step=32)
    if not 1 <= args.patience <= 300:
        raise ValueError("提前停止耐心须为 1 至 300 轮。")
    if not ROOT.joinpath("assets", "yolo26s.pt").is_file():
        raise ValueError("找不到固定的 YOLO26s 初始模型 assets/yolo26s.pt。")
    root.mkdir(parents=True, exist_ok=True)
    cancel = root / "cancel.request"
    if any(p != cancel for p in root.iterdir()):
        raise ValueError("请选择新的寻优输出目录。")
    output = root / "trials"
    output.mkdir()
    trials = [
        {"id": f"e{e}-b{b}-s{s}", "epochs": e, "batch": b, "imgsz": s, "state": "pending", "attempts": []}
        for e, b, s in product(epochs, batches, sizes)
    ]
    report = {
        "status": "running", "created": datetime.now().isoformat(timespec="seconds"),
        "run": str(root), "dataset": str(data), "seed": SEED,
        "patience": args.patience, "auto_batch_fraction": AUTO_BATCH,
        "trials": trials, "baseline": None, "recommended": None,
    }
    save_report(report, root)

    def check_stop():
        if cancel.exists():
            raise SearchStopped

    try:
        with TemporaryDirectory(prefix="snapshot-", dir=root) as directory:
            work = Path(directory)
            emit(EVENT, trial=0, total=len(trials), message="固定训练和验证样本、标注与初始权重")
            datasets, initial, records = snapshot(data, ROOT / "assets" / "yolo26s.pt", work, check_stop)
            report["initial_sha256"] = sha256(initial)
            report["counts"] = {name: len(items) for name, items in records.items()}
            report["counts"]["full_board"] = sum(row["full_board"] for row in records["val"])
            report["board_selection"] = "指定的完整棋盘照片" if "full_board_val" in yaml.safe_load(
                data.read_text(encoding="utf-8-sig")) else "符合标准开局 32 枚棋子构成的照片"
            manifest = work / "snapshot.json"
            write_json(manifest, records)
            shutil.copyfile(manifest, root / "dataset-manifest.json")
            report["data_sha256"] = sha256(manifest)
            run_spec = {
                "data": str(datasets), "initial": str(initial), "manifest": str(manifest),
                "patience": args.patience, "seed": SEED,
            }
            if args.baseline and args.baseline.is_file():
                previous = work / "installed.onnx"
                shutil.copyfile(args.baseline, previous)
                status = {"trial": 0, "total": len(trials), "message": "检查当前默认模型"}
                emit(EVENT, **status)
                report["baseline"] = execute_worker(dict(run_spec, reference=str(previous)), root / "baseline", status, check_stop)
                report["baseline"]["model_sha256"] = sha256(previous)
            for index, row in enumerate(trials, 1):
                run_trial(report, row, run_spec, output, index, check_stop)
                selected = best_trial(trials)
                report["recommended"] = selected["id"] if selected else None
                save_report(report, root)
        report["status"] = "completed"
    except (SearchStopped, KeyboardInterrupt):
        report["status"] = "cancelled"
        for row in trials:
            if row["state"] == "running":
                row["state"] = "cancelled"
    except (OSError, ValueError, RuntimeError) as error:
        report.update(status="failed", error=str(error))
    finally:
        cancel.unlink(missing_ok=True)
    save_report(report, root)
    selection = best_trial(trials)
    emit(
        RESULT, run=str(root), report=str(root / "report.html"), status=report["status"],
        onnx=selection["onnx"] if selection and report["status"] == "completed" else None,
        checkpoint=selection["checkpoint"] if selection and report["status"] == "completed" else None,
        recommended=report["recommended"], counts=report.get("counts"), error=report.get("error"),
    )
    return 0 if report["status"] == "completed" and selection else 130 if report["status"] == "cancelled" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_experiment_data())
    parser.add_argument("--epochs", default=None)
    parser.add_argument("--batches", default=None)
    parser.add_argument("--sizes", default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    root = (args.run_dir or ROOT / "runs" / f"tune-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}").resolve()
    with exclusive_training():
        from experiment import run
        if args.patience is not None and not 1 <= args.patience <= 300:
            raise ValueError("停止耐心须为 1–300 轮。")
        limits = {k:v for k,v in {
            "epochs":csv_numbers(args.epochs,1,300) if args.epochs else None,
            "batches":csv_numbers(args.batches,1,32,auto=True) if args.batches else None,
            "sizes":csv_numbers(args.sizes,320,1280,step=32) if args.sizes else None,
            "patience":args.patience}.items() if v is not None}
        if args.baseline:
            print("独立测试仅评估本次锁定模型。基准模型参数已记录："+str(args.baseline),flush=True)
        return run(dataset_path(args.data),root,limits=limits)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"寻优失败。{error}", file=sys.stderr, flush=True)
        raise SystemExit(1)

