"""Train and export a YOLO26 model with the Verity Robot class mapping."""
import argparse
import ast
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = (
    "baizi", "heizi", "heiche", "heima", "heixiang", "heishi", "heijiang",
    "heipao", "heibing", "hongche", "hongma", "hongxiang", "hongshi",
    "hongshuai", "hongpao", "hongbing", "hand",
)


def dataset_path(path):
    import yaml

    path = path.resolve()
    if not path.is_file() or path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"请选择有效的本地数据集 YAML 文件：{path}")
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"数据集 YAML 格式错误：{error}") from error
    if not isinstance(config, dict) or not config.get("train") or not config.get("val"):
        raise ValueError("数据集 YAML 需要指定 train 和 val。")
    if config.get("download"):
        raise ValueError("请先准备好本地图像，再从数据集 YAML 中移除 download 项。")
    names = config.get("names")
    if isinstance(names, dict):
        by_number = {str(key): name for key, name in names.items()}
        if len(names) == len(by_number) == len(CLASS_NAMES):
            names = [by_number.get(str(i)) for i in range(len(CLASS_NAMES))]
    if names != list(CLASS_NAMES) or config.get("nc", len(CLASS_NAMES)) != len(CLASS_NAMES):
        expected = ", ".join(CLASS_NAMES)
        raise ValueError(f"数据集类别需要按Verity Robot的编号 0–16 排列：{expected}")
    return path


@contextmanager
def exclusive_training():
    """Allow one worker per training directory across Windows sessions."""
    root_key = os.path.normcase(str(ROOT)).encode("utf-8")
    mutex_name = r"Global\Verity Robot-YOLO26-" + hashlib.sha256(root_key).hexdigest()

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_mutex = kernel32.CreateMutexExW
    create_mutex.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD)
    create_mutex.restype = wintypes.HANDLE
    wait_for_mutex = kernel32.WaitForSingleObject
    wait_for_mutex.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    wait_for_mutex.restype = wintypes.DWORD
    release_mutex = kernel32.ReleaseMutex
    release_mutex.argtypes = (wintypes.HANDLE,)
    release_mutex.restype = wintypes.BOOL
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL

    synchronize = 0x00100000
    mutex_modify_state = 0x0001
    mutex = create_mutex(None, mutex_name, 0, synchronize | mutex_modify_state)
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error(), "无法创建或打开训练互斥锁")

    try:
        result = wait_for_mutex(mutex, 0)
        if result == 0x102:  # WAIT_TIMEOUT
            raise RuntimeError("Verity Robot已有一个训练任务在运行。")
        if result not in (0, 0x80):  # WAIT_OBJECT_0, WAIT_ABANDONED
            raise ctypes.WinError(ctypes.get_last_error(), "无法获取训练互斥锁")
        try:
            yield
        finally:
            release_mutex(mutex)
    finally:
        close_handle(mutex)


def log_epoch(trainer):
    progress = {"epoch": trainer.epoch + 1, "epochs": trainer.epochs}
    print("\nVERITY_ROBOT_TRAIN_PROGRESS " + json.dumps(progress), flush=True)


def verify_export(path, imgsz):
    import onnx

    onnx.checker.check_model(str(path))
    model = onnx.load(path, load_external_data=False)
    metadata = {item.key: item.value for item in model.metadata_props}
    expected = dict(enumerate(CLASS_NAMES))
    names = ast.literal_eval(metadata.get("names", "{}"))
    if metadata.get("task") != "detect" or metadata.get("end2end") != "True" or names != expected:
        raise RuntimeError("导出的 ONNX 模型缺少Verity Robot需要的识别类型或类别编号。")

    inputs, outputs = model.graph.input, model.graph.output
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("导出的 ONNX 模型需要一个图像输入和一个识别结果输出。")
    input_tensor = inputs[0].type.tensor_type
    output_tensor = outputs[0].type.tensor_type
    input_dims = [dimension.dim_value for dimension in input_tensor.shape.dim]
    output_dims = [dimension.dim_value for dimension in output_tensor.shape.dim]
    if input_tensor.elem_type != onnx.TensorProto.FLOAT or input_dims != [1, 3, imgsz, imgsz]:
        raise RuntimeError("导出的 ONNX 图像输入格式不符合识别窗口要求。")
    if output_tensor.elem_type != onnx.TensorProto.FLOAT or (
        len(output_dims) != 3 or output_dims[0] != 1 or output_dims[1] < 1 or output_dims[2] != 6
    ):
        raise RuntimeError("导出的 ONNX 棋子识别结果格式不符合识别窗口要求。")


def train(args, data):
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "settings")

    import torch
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise RuntimeError("当前训练环境找不到 CUDA 显卡，请检查 NVIDIA 驱动和 PyTorch。")
    initial_weights = ROOT / "assets" / "yolo26s.pt"
    if not initial_weights.is_file():
        raise RuntimeError(f"找不到 YOLO26s 初始权重：{initial_weights}")
    settings.update({"sync": False, "wandb": False})
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    model = YOLO(str(initial_weights))
    model.add_callback("on_fit_epoch_end", log_epoch)
    metrics = model.train(
        data=str(data),
        project=str(args.project.resolve()),
        name=f"chess-yolo26s-{datetime.now():%Y%m%d-%H%M%S}",
        epochs=args.epochs,
        patience=12,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=0,
        workers=0,
        fliplr=0.0,
        flipud=0.0,
    )

    best = Path(model.trainer.best).resolve()
    if not best.is_file():
        raise RuntimeError("训练结束但没有生成 best.pt。")
    print(f"\nBest checkpoint: {best}", flush=True)
    exported = Path(YOLO(str(best)).export(
        format="onnx", imgsz=args.imgsz, opset=12, simplify=False, nms=False, device="cpu"
    )).resolve()
    if not exported.is_file():
        raise RuntimeError("模型导出结束但没有生成 ONNX 文件。")
    verify_export(exported, args.imgsz)
    print(f"\nONNX model: {exported}", flush=True)

    result = {
        "run": str(best.parent.parent),
        "checkpoint": str(best),
        "onnx": str(exported),
        "model": "yolo26s",
        "imgsz": args.imgsz,
        "dataset": str(data),
        "requested_epochs": args.epochs,
        "epochs_completed": model.trainer.epoch + 1,
        "metrics": {
            key: float(value) for key, value in metrics.results_dict.items()
            if math.isfinite(float(value))
        },
    }
    manifest = best.parent.parent / "training-result.json"
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    pending = manifest.with_suffix(".tmp")
    pending.write_text(payload + "\n", encoding="utf-8")
    pending.replace(manifest)
    print("VERITY_ROBOT_TRAIN_RESULT " + payload, flush=True)


def default_experiment_data():
    return ROOT / "dataset-owner-shuffled-20261126" / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_experiment_data())
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("训练轮数和批大小需为正整数。")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("输入尺寸需为 32 的正整数倍。")
    data = dataset_path(args.data)
    with exclusive_training():
        from experiment import run
        from uuid import uuid4
        folder = args.project.resolve() / f"fixed-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
        code = run(data, folder, fixed=[args.epochs, args.batch_size, args.imgsz])
        if code == 0:
            record = json.loads((folder / "experiment.json").read_text(encoding="utf8"))
            print("VERITY_ROBOT_TRAIN_RESULT " + json.dumps(record["result"], ensure_ascii=False), flush=True)
        raise SystemExit(code)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n训练已停止。", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"\n训练失败：{error}", file=sys.stderr, flush=True)
        raise SystemExit(1)

