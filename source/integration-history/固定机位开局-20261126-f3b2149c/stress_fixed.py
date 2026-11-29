"""Stress the unchanged camera geometry with mild brightness, noise and subpixel jitter."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
from time import perf_counter
from unittest.mock import MagicMock
import json
import sys

import cv2
import numpy as np

stage, project, prior, model, app = map(Path, sys.argv[1:])
sys.path.insert(0, str(project / "integration"))
import yolo26_detector
robot = ModuleType("robot")
robot.__path__ = [str(stage), str(prior)]
robot.LOG = MagicMock()
robot.chess = MagicMock()
robot.manual_chess = MagicMock()
sys.modules.update({"robot": robot, "robot.tools": MagicMock(), "robot.yolo26_detector": yolo26_detector})
from robot.vision_chess import OpeningRecognizer
from robot.opening_grid import BoardModels, board_light

cv2.setNumThreads(2)
rng = np.random.default_rng(1412)
example = Path(r"G:\chess_trainset") / "frame_20261126_015300_241a519d_000015.jpg"
frame = cv2.imdecode(np.fromfile(example, dtype=np.uint8), 1)
expected = {
    (x, y): value
    for y, row in enumerate((
        "RNBAKABNR", ".........", ".C.....C.", "P.P.P.P.P", ".........",
        ".........", "p.p.p.p.p", ".c.....c.", ".........", "rnbakabnr"
    )) for x, value in enumerate(row) if value != "."
}
detector = yolo26_detector.Yolo26Detector(model)
window = SimpleNamespace(self_yolo=SimpleNamespace(pieces=detector))
decoder = OpeningRecognizer(window, app / "xiangqi_vision")
decoder.models = BoardModels(app / "xiangqi_vision", pose_file=stage / "upstream" / "4_v6-0301.onnx")
anchor = decoder.scan(frame, expected)
assert anchor.view is not None
rows = []
for scale in (.60, .80, 1.00, 1.10):
    for dx, dy, noise in ((-.6,.35,0.), (.45,-.35,1.4), (.10,.75,2.0)):
        matrix = np.float32(((1,0,dx),(0,1,dy)))
        shifted = cv2.warpAffine(frame, matrix, frame.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        adjusted = np.clip(shifted.astype(np.float32) * scale +
                           rng.normal(0., noise, shifted.shape).astype(np.float32), 0, 255).astype(np.uint8)
        t = perf_counter()
        fresh = decoder.scan(adjusted, expected)
        # Compare independent frames at a settled exposure and keep the sudden-change check separately.
        next_frame = np.clip(adjusted.astype(np.float32) + rng.normal(0., .65, adjusted.shape), 0, 255).astype(np.uint8)
        stable_at_exposure = fresh.tracker is not None and fresh.tracker.verify(next_frame)
        verified_at_exposure = stable_at_exposure and decoder.confirm(next_frame, fresh.view.corners, expected)[0]
        stable = anchor.tracker.verify(adjusted)
        checked, _ = decoder.confirm(adjusted, anchor.view.corners, expected) if stable else (False, None)
        rows.append(dict(scale=scale, translation=[dx,dy], noise=noise, scan=fresh.count,
                         opening_ok=fresh.view is not None, stable=bool(stable), confirmed_at_fixed_pose=checked,
                         verified_at_settled_exposure=bool(verified_at_exposure),
                         luma=board_light(fresh.warped) if fresh.warped is not None else None,
                         seconds=round(perf_counter()-t,3)))
result = dict(source=example.name, simulated_exposure_noise_shift=True,
              passed=sum(row["opening_ok"] and row["stable"] and row["confirmed_at_fixed_pose"] for row in rows),
              count=len(rows), settled_passes=sum(row["verified_at_settled_exposure"] for row in rows), trials=rows)
print(result["passed"], "/", result["count"], [(r["scale"],r["scan"]) for r in rows if not r["opening_ok"]])
(stage/"fixed-replay-stress.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
