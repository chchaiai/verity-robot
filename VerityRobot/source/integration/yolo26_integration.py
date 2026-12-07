"""Attach YOLO26 chess recognition to the original detection window."""

from datetime import datetime
import os
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4

if __package__:
    from .yolo26_detector import CLASS_NAMES, PIECE_CLASS_IDS, Yolo26Detector
else:
    from yolo26_detector import CLASS_NAMES, PIECE_CLASS_IDS, Yolo26Detector


LEGACY_NAMES = CLASS_NAMES[:-1] + ("card", "cap", "hand")
LEGACY_RUN = Path("yolov5") / "runs" / "train" / "exp"
ACTIVE_MODEL = Path("xiangqi_vision") / "yolo26-chess.onnx"
PIECE_CONFIDENCE = 0.25


def _app_dir(path=None):
    if path is not None:
        return Path(path).resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _commit_model(staged, destination):
    if not destination.exists():
        if os.name != "nt":
            os.replace(staged, destination)
            return
        try:
            os.rename(staged, destination)
            return
        except FileExistsError:
            # Another confirmed install created it while this candidate was being verified.
            pass

    backups = destination.parent / "model-backups"
    backups.mkdir(exist_ok=True)
    backup = backups / f"yolo26-chess-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.onnx"
    if os.name != "nt":
        shutil.copyfile(destination, backup)
        os.replace(staged, destination)
        return

    import ctypes
    from ctypes import wintypes

    replace_file = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    replace_file.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                             wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID)
    replace_file.restype = wintypes.BOOL
    if not replace_file(str(destination), str(staged), str(backup), 0, None, None):
        error = ctypes.WinError(ctypes.get_last_error())
        if backup.is_file() and not destination.exists():
            try:
                os.rename(backup, destination)
            except FileExistsError:
                pass
        raise error


def apply_candidate(model_path, app_dir=None, model_constructor=None):
    """Verify a complete candidate before replacing the default model file."""
    constructor = model_constructor if model_constructor is not None else Yolo26Detector
    source = Path(model_path).resolve()
    if not source.is_file() or source.suffix.lower() != ".onnx":
        raise ValueError("请选择训练导出的 YOLO26 ONNX 文件。")
    destination = _app_dir(app_dir) / ACTIVE_MODEL
    if source == destination.resolve():
        constructor(source)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".yolo26-", suffix=".onnx", delete=False
    ) as temporary:
        staged = Path(temporary.name)
    try:
        shutil.copyfile(source, staged)
        detector = constructor(staged)
        if model_constructor is None:
            import numpy as np

            detector.detect(np.zeros((480, 640, 3), dtype=np.uint8), conf_threshold=PIECE_CONFIDENCE)
            del detector
        _commit_model(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination


class _HybridModel:
    def __init__(self, pieces, legacy, annotator, colors):
        self.pieces = pieces
        self.legacy = legacy
        self.annotator = annotator
        self.colors = colors

    def detect(self, frame):
        detections = self.pieces.detect(
            frame, conf_threshold=getattr(self.pieces, "confidence", PIECE_CONFIDENCE),
            classes=PIECE_CLASS_IDS, max_det=self.legacy.max_det,
        )
        height, width = frame.shape[:2]
        annotated = self.annotator(
            frame.copy(), line_width=self.legacy.line_thickness, example=str(self.pieces.names)
        )
        normalized = []
        for x0, y0, x1, y1, confidence, class_id in reversed(detections):
            x0, y0, x1, y1 = map(float, (x0, y0, x1, y1))
            class_id = int(class_id)
            normalized.append([
                (x0 + x1) / (2 * width), (y0 + y1) / (2 * height),
                (x1 - x0) / width, (y1 - y0) / height, class_id,
            ])
            label = None
            if not self.legacy.hide_labels:
                label = self.pieces.names[class_id]
                if not self.legacy.hide_conf:
                    label = f"{label} {confidence:.2f}"
            box = [round(value) for value in (x0, y0, x1, y1)]
            annotated.box_label(box, label, color=self.colors(class_id, True))
        return annotated.result(), normalized


class _LegacyWindowView:
    """Run original methods with the original detector and the same window state."""

    def __init__(self, window, model, run_original):
        self._window = window
        self.self_yolo = model
        self._run_original = run_original

    def __getattr__(self, name):
        return getattr(self._window, name)

    def run_yolo(self, frame):
        return self._run_original(self, frame)


def _validate_legacy_names(names):
    if isinstance(names, dict):
        names = tuple(names.get(index, names.get(str(index))) for index in range(len(names)))
    if tuple(names) != LEGACY_NAMES:
        raise ValueError("原版模型的手部检测类别与数据配置不一致。")


def install_detection(namespace, app_dir=None):
    """Keep application window behavior and select YOLO26 in the chess modes."""
    cls = namespace["DetecterWindow"]
    if getattr(cls, "_yolo26_installed", False):
        return

    base = _app_dir(app_dir)
    installed = base / ACTIVE_MODEL
    legacy_weights = base / LEGACY_RUN / "weights" / "best.pt"
    legacy_data = base / LEGACY_RUN / "data.yaml"
    original_window = cls.window
    original_load = cls.load_model
    original_run = cls.run_yolo
    original_safety = cls.safe_detect

    def window(self, root):
        original_window(self, root)
        if installed.is_file():
            self.path.set(str(installed))

    def select_path(self):
        selected = namespace["filedialog"].askopenfilename(
            parent=self.root, initialdir=str(Path(self.path.get()).parent),
            title="选择识别模型",
            filetypes=(("识别模型", ("*.onnx", "*.pt")), ("所有文件", "*.*")),
        )
        if selected:
            self.path.set(os.path.normpath(selected))

    def load_model(self):
        path = Path(self.path.get())
        if path.suffix.lower() == ".pt":
            return original_load(self)
        if not path.is_file() or path.suffix.lower() != ".onnx":
            self.status.set("请选择有效的 YOLO26 ONNX 或原版 .pt 模型")
            return None

        device = self.inp1.get().strip().lower()
        self.model_button.configure(state="disabled")
        self.status.set("正在加载 YOLO26 模型和原版手部检测")

        def load():
            if not legacy_weights.is_file() or not legacy_data.is_file():
                raise FileNotFoundError("缺少原版手部检测模型或类别配置。")
            if device != "cpu":
                from torch.cuda import is_available

                if not is_available():
                    raise RuntimeError("当前 GPU 运行环境不可用，请输入 cpu")
            config = namespace["YamlHandler"](str(legacy_data)).read_yaml()
            _validate_legacy_names(config["names"])
            pieces = Yolo26Detector(path)
            detector_type = namespace["YoloDetecter"]
            legacy = detector_type(weights=str(legacy_weights), device="cpu" if device == "cpu" else 0)
            _validate_legacy_names(legacy.model.names)
            drawing = detector_type.detect.__globals__
            return _HybridModel(pieces, legacy, drawing["Annotator"], drawing["colors"])

        def ready(model):
            namespace["GlobalVar"].set_value("DATA_YAML_PATH", str(legacy_data))
            self.self_yolo = model
            for widget in (self.path_label, self.path_entry, self.patth_button,
                           self.model_button, self.label1, self.inp1):
                widget.grid_forget()
            self.camera_label.grid(row=3, column=0)
            self.cameraselect.grid(row=3, column=1)
            self.refresh_camera.grid(row=3, column=2)
            self.refresh_cameras()

        def failed(message):
            self.model_button.configure(state="normal")
            self.status.set(f"模型加载失败：{message}")

        return self.background(load, ready, failed)

    def run_yolo(self, frame):
        model = self.self_yolo
        if not isinstance(model, _HybridModel):
            return original_run(self, frame)
        if self.detection_mode in (0, 2):
            with self.model_lock:
                return model.detect(frame)
        return original_run(_LegacyWindowView(self, model.legacy, original_run), frame)

    def safe_detect(self):
        model = self.self_yolo
        if isinstance(model, _HybridModel):
            return original_safety(_LegacyWindowView(self, model.legacy, original_run))
        return original_safety(self)

    cls.window = window
    cls.select_path = select_path
    cls.load_model = load_model
    cls.run_yolo = run_yolo
    cls.safe_detect = safe_detect
    cls._yolo26_installed = True
