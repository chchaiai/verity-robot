"""Run Verity Robot's end-to-end YOLO26 detector in the bundled ONNX Runtime."""

import ast
import os
from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = (
    "baizi", "heizi", "heiche", "heima", "heixiang", "heishi", "heijiang", "heipao", "heibing",
    "hongche", "hongma", "hongxiang", "hongshi", "hongshuai", "hongpao", "hongbing", "hand",
)
PIECE_CLASS_IDS = tuple(range(2, 16))
AUX_CLASS_IDS = (0, 1, 16)


class Yolo26Detector:
    """Return detections as x1, y1, x2, y2, confidence, class_id rows.

    The model takes one RGB frame in NCHW layout and applies detection
    selection internally. No additional non-maximum suppression is needed.
    """

    def __init__(self, model_path):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.is_file() or self.model_path.suffix.lower() != ".onnx":
            raise ValueError("请选择有效的 YOLO26 ONNX 文件。")

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("YOLO26 模型应包含一个图像输入和一个检测输出。")

        image_input = inputs[0]
        image_shape = image_input.shape
        if (image_input.type != "tensor(float)" or len(image_shape) != 4
                or list(image_shape[:2]) != [1, 3]
                or not all(isinstance(side, int) and side > 0 for side in image_shape[2:])):
            raise ValueError("YOLO26 模型需要固定尺寸、单张 RGB 图像的 FP32 输入。")
        result_output = outputs[0]
        result_shape = result_output.shape
        if (result_output.type != "tensor(float)" or len(result_shape) != 3
                or result_shape[0] != 1 or result_shape[2] != 6
                or not isinstance(result_shape[1], int) or result_shape[1] <= 0):
            raise ValueError("YOLO26 模型的检测结果应由边框、置信度和类别组成。")

        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get("task") != "detect" or metadata.get("end2end", "").lower() != "true":
            raise ValueError("请选择端到端导出的 YOLO26 检测模型。")
        names = ast.literal_eval(metadata.get("names") or "{}")
        expected_names = dict(enumerate(CLASS_NAMES))
        if names != expected_names:
            raise ValueError("模型类别顺序与Verity Robot的 17 个类别不一致。")

        self.confidence = float(metadata.get("veritybot_confidence", 0.25))
        if not 0 <= self.confidence <= 1:
            raise ValueError("模型的置信度阈值无效。")
        self.names = expected_names
        self.input_size = (image_shape[3], image_shape[2])
        self._input_shape = tuple(image_shape)
        self._result_shape = tuple(result_shape)
        self._input_name = image_input.name
        self._output_name = result_output.name

    def infer(self, tensor):
        """Run inference on one already normalized RGB NCHW frame."""
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if tensor.shape != self._input_shape:
            raise ValueError("图像尺寸与 YOLO26 模型要求不符。")
        result, = self.session.run([self._output_name], {self._input_name: tensor})
        if result.shape != self._result_shape:
            raise RuntimeError("YOLO26 返回了意外的检测结果格式。")
        return result[0]

    def detect(self, frame_bgr, conf_threshold=None, classes=None, max_det=300):
        """Restore model boxes to the pixel coordinates of a uint8 BGR frame."""
        if (frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3
                or frame_bgr.dtype != np.uint8 or not frame_bgr.size):
            raise ValueError("YOLO26 需要有效的 8 位 BGR 图像。")
        if conf_threshold is None:
            conf_threshold = self.confidence
        if not 0 <= conf_threshold <= 1 or max_det < 0:
            raise ValueError("检测置信度或返回数量无效。")

        height, width = frame_bgr.shape[:2]
        input_width, input_height = self.input_size
        ratio = min(input_width / width, input_height / height)
        scaled_width = max(1, round(width * ratio))
        scaled_height = max(1, round(height * ratio))
        if (scaled_width, scaled_height) != (width, height):
            resized = cv2.resize(frame_bgr, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr

        horizontal_pad = (input_width - scaled_width) / 2
        vertical_pad = (input_height - scaled_height) / 2
        left = round(horizontal_pad - 0.1)
        top = round(vertical_pad - 0.1)
        right = input_width - scaled_width - left
        bottom = input_height - scaled_height - top
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = padded[:, :, ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(rgb[None], dtype=np.float32) / np.float32(255.0)
        rows = self.infer(tensor)

        finite = np.isfinite(rows).all(axis=1)
        rows = rows[finite & (rows[:, 4] >= conf_threshold) & (rows[:, 4] <= 1)]
        class_ids = rows[:, 5]
        valid_class = (class_ids >= 0) & (class_ids < len(self.names)) & (class_ids == np.floor(class_ids))
        if classes is not None:
            valid_class &= np.isin(class_ids, tuple(classes))
        rows = rows[valid_class]
        rows[:, [0, 2]] = np.clip((rows[:, [0, 2]] - left) / ratio, 0, width)
        rows[:, [1, 3]] = np.clip((rows[:, [1, 3]] - top) / ratio, 0, height)
        rows = rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
        return rows[:max_det]
