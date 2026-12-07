"""Train or evaluate one candidate in its own process."""
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import traceback

from train_chess import ROOT, verify_export
from tune_report import write_json


sys.path.insert(0, str(ROOT / "integration"))
MIB = 1024 ** 2
EPOCH_EVENT = "VERITY_ROBOT_TUNE_EPOCH "
METRICS = {
    "map50_95": "metrics/mAP50-95(B)",
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
}


class BatchReduced(RuntimeError):
    def __init__(self, batch):
        super().__init__(f"CUDA 显存不足，训练器将批大小降低为 {batch}。")
        self.batch = batch


def whole_board_matches(detections, labels, shape, threshold=0.50):
    """Require a one-to-one, class-aware IoU match for every annotated piece."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not labels or len(detections) != len(labels):
        return False
    height, width = shape[:2]
    truth = np.asarray(labels, dtype=float)
    center = truth[:, 1:3] * (width, height)
    radius = truth[:, 3:5] * (width / 2, height / 2)
    expected = np.column_stack((center - radius, center + radius))
    expected = np.clip(expected, 0, (width, height, width, height))
    predicted = detections[:, :4]
    overlap_start = np.maximum(predicted[:, None, :2], expected[None, :, :2])
    overlap_end = np.minimum(predicted[:, None, 2:], expected[None, :, 2:])
    overlap = np.maximum(overlap_end - overlap_start, 0).prod(axis=2)
    union = (
        (predicted[:, 2:] - predicted[:, :2]).prod(axis=1)[:, None]
        + (expected[:, 2:] - expected[:, :2]).prod(axis=1)[None, :] - overlap
    )
    eligible = (overlap >= threshold * union) & (union > 0) & (detections[:, 5, None] == truth[None, :, 0])
    left, right = linear_sum_assignment(eligible.astype(np.int8), maximize=True)
    return bool(eligible[left, right].all())


def evaluate_onnx(model, manifest):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from yolo26_detector import PIECE_CLASS_IDS, Yolo26Detector
    from yolo26_integration import PIECE_CONFIDENCE
    from tune_chess import read_labels

    detector = Yolo26Detector(model)
    records = json.loads(manifest.read_text(encoding="utf-8"))["val"]
    samples = []
    outcomes = {}
    cv2.setNumThreads(1)
    for index, entry in enumerate(records):
        image = manifest.parent / entry["file"]
        frame = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法打开验证照片 {Path(entry['original_image']).name}。")
        if index == 0:
            for _ in range(4):
                detector.detect(frame, conf_threshold=PIECE_CONFIDENCE, classes=PIECE_CLASS_IDS)
        for _ in range(2):
            start = perf_counter()
            boxes = detector.detect(frame, conf_threshold=PIECE_CONFIDENCE, classes=PIECE_CLASS_IDS)
            samples.append((perf_counter() - start) * 1000)
        if entry["full_board"]:
            annotation = manifest.parent / "labels" / "val" / (image.stem + ".txt")
            pieces = [row for row in read_labels(annotation) if row[0] in PIECE_CLASS_IDS]
            outcomes[entry["file"]] = whole_board_matches(boxes, pieces, frame.shape)
    correct = sum(outcomes.values())
    return {
        "board": {
            "accuracy": correct / len(outcomes) if outcomes else None,
            "correct": correct, "total": len(outcomes), "iou": 0.50,
            "confidence": PIECE_CONFIDENCE, "images": outcomes,
        },
        "latency": {
            "p50_ms": float(np.percentile(samples, 50)), "p95_ms": float(np.percentile(samples, 95)),
            "samples": len(samples), "warmups": 4,
            "provider": "CPUExecutionProvider", "onnxruntime": ort.__version__,
            "input_size": list(detector.input_size),
        },
    }


def train(job, observed, manifest):
    os.environ["YOLO_CONFIG_DIR"] = str(manifest.parent / "settings")
    os.environ["MPLCONFIGDIR"] = str(manifest.parent / "matplotlib")
    import torch
    from ultralytics import YOLO, __version__, settings
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.autobatch import check_train_batch_size

    if not torch.cuda.is_available():
        raise RuntimeError("当前训练环境找不到 CUDA 显卡。")
    settings.update({"sync": False, "wandb": False})
    device = torch.cuda.current_device()
    torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    model = YOLO(job["initial"])
    train_rows = json.loads(manifest.read_text(encoding="utf-8"))["train"]

    class BudgetedDetectionTrainer(DetectionTrainer):
        def auto_batch(self):
            # Keep the largest profiling request proportional to available device memory and image area.
            available, capacity = torch.cuda.mem_get_info(self.device)
            side = self.args.imgsz
            cap = max(1, min(16, len(train_rows), int(16 * (640 / side) ** 2 * available / capacity)))
            observed["autobatch_probe_limit"] = cap
            estimate = check_train_batch_size(
                model=self.model, imgsz=side, amp=bool(self.amp), batch=self.batch_size,
                max_num_obj=4 * max(row["boxes"] for row in train_rows), dataset_size=cap,
            )
            return min(cap, estimate)

    def training_started(trainer):
        observed["effective_batch"] = int(trainer.batch_size)
        observed["loader_batch"] = int(trainer.train_loader.batch_size)
        observed["amp_enabled"] = bool(trainer.amp)
        observed["autobatch_peak_mib"] = round(torch.cuda.max_memory_reserved(device) / MIB, 1)
        torch.cuda.reset_peak_memory_stats(device)

    def ensure_batch(trainer):
        batch = int(trainer.batch_size)
        if batch < observed["effective_batch"]:
            raise BatchReduced(batch)

    def epoch_completed(trainer):
        ensure_batch(trainer)
        print("\n" + EPOCH_EVENT + json.dumps({"epoch": trainer.epoch + 1, "epochs": trainer.epochs}), flush=True)

    def checkpoint_saved(trainer):
        if trainer.fitness is not None and trainer.fitness == trainer.best_fitness:
            observed["best_epoch"] = trainer.epoch + 1

    model.add_callback("on_train_start", training_started)
    model.add_callback("on_train_epoch_start", ensure_batch)
    model.add_callback("on_train_epoch_end", epoch_completed)
    model.add_callback("on_model_save", checkpoint_saved)
    started = perf_counter()
    metrics = model.train(
        trainer=BudgetedDetectionTrainer, data=job["data"], project=str(Path.cwd()), name="fit", device=0,
        epochs=job["epochs"], patience=job["patience"], imgsz=job["imgsz"], batch=job["batch"],
        seed=job["seed"], deterministic=True, amp=True, workers=0, cache=False,
        optimizer="AdamW", lr0=0.000476, momentum=0.9,
        fliplr=0.0, flipud=0.0, close_mosaic=0, multi_scale=0.0,
        plots=False, verbose=False,
    )
    ensure_batch(model.trainer)
    gpu = {
        "name": torch.cuda.get_device_name(device),
        "total_mib": round(total / MIB, 1), "free_at_start_mib": round(free / MIB, 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / MIB, 1),
        "setup_peak_reserved_mib": observed["autobatch_peak_mib"],
    }
    seconds = round(perf_counter() - started, 2)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError("训练结束但没有生成最佳权重。")
    with (best.parent.parent / "results.csv").open(encoding="utf-8-sig", newline="") as file:
        last = max(int(row["epoch"]) for row in csv.DictReader(file))
    final = {key: float(metrics.results_dict[field]) for key, field in METRICS.items()}
    if any(not math.isfinite(value) for value in final.values()):
        raise RuntimeError("最佳检查点的验证结果无效。")
    size = job["imgsz"]
    exported = Path(YOLO(str(best)).export(
        format="onnx", imgsz=size, opset=12, simplify=False, nms=False, device="cpu"
    )).resolve()
    verify_export(exported, size)
    import onnx

    graph = onnx.load(exported, load_external_data=False)
    opsets = {entry.domain or "ai.onnx": entry.version for entry in graph.opset_import}
    # The original application bundles ONNX Runtime 1.10.
    if graph.ir_version > 8 or opsets != {"ai.onnx": 12}:
        raise RuntimeError("导出的 ONNX 超出原版运行时的兼容范围。")
    return {
        **observed, "metrics": final, "gpu": gpu, "seconds": seconds, "ultralytics": __version__,
        "epochs_completed": last, "early_stopped": last < job["epochs"],
        "checkpoint": str(best.resolve()), "onnx": str(exported),
        "onnx_contract": {"ir": graph.ir_version, "opsets": opsets, "compatible_runtime": "1.10"},
        **evaluate_onnx(exported, manifest),
    }


def run():
    job_path = Path(sys.argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    manifest = Path(job["manifest"])
    observed = {}
    try:
        result = evaluate_onnx(Path(job["reference"]), manifest) if job.get("reference") else train(job, observed, manifest)
        result["state"] = "ok"
    except BatchReduced as error:
        result = dict(observed, state="oom", error=str(error), retry_batch=error.batch)
    except Exception as error:
        traceback.print_exc()
        text = str(error)
        oom = (type(error).__name__ == "OutOfMemoryError"
               or re.search(r"cuda.*out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|"
                            r"no usable batch size found while profiling", text, re.IGNORECASE))
        result = dict(observed, state="oom" if oom else "failed", error=text)
    write_json(job_path.with_name("outcome.json"), result)
    return 0 if result["state"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(run())

