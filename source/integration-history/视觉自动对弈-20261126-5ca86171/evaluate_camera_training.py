"""Choose the strongest fixed-validation checkpoint and evaluate the held-out recording."""
import json,os
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np

project, pilot, final, dataset=map(Path,sys.argv[1:])
sys.path[:0]=[str(project),str(project/"integration")]
from tune_chess import OPENING_PIECES,best_trial,read_labels
from tune_trial import whole_board_matches
from yolo26_detector import Yolo26Detector,PIECE_CLASS_IDS

a=json.loads((pilot/"tuning-result.json").read_text(encoding="utf8"))
b=json.loads((final/"tuning-result.json").read_text(encoding="utf8"))
assert a["status"]==b["status"]=="completed"
for field in ("seed","initial_sha256","data_sha256"):
    assert a[field]==b[field],field
winner=best_trial(a["trials"]+b["trials"])
if winner is None:
    raise RuntimeError("No valid training result")
pick=Path(winner["onnx"])
weight=Path(winner["checkpoint"])
print("Evaluating",winner["id"],pick,flush=True)

model=Yolo26Detector(pick)
cv2.setNumThreads(2)
items=[]
all_images=sorted((dataset/"images"/"test").iterdir())
debug=final/"held-out-metrics"
debug.mkdir(exist_ok=True)
os.environ["YOLO_CONFIG_DIR"]=str(debug/"settings")
os.environ["MPLCONFIGDIR"]=str(debug/"matplotlib")
from ultralytics import YOLO
import torch
test=YOLO(str(weight)).val(
    data=str(dataset/"data.yaml"), split="test", batch=2, workers=0,
    imgsz=winner["imgsz"], device=0 if torch.cuda.is_available() else "cpu",
    plots=False, verbose=False, project=str(debug), name="test", exist_ok=True,
)
keys={"map50_95":"metrics/mAP50-95(B)","map50":"metrics/mAP50(B)",
      "precision":"metrics/precision(B)","recall":"metrics/recall(B)"}
scores={k:float(test.results_dict[v]) for k,v in keys.items()}
from time import perf_counter
latency=[]
for photo in all_images:
    frame=cv2.imdecode(np.fromfile(photo,dtype=np.uint8),cv2.IMREAD_COLOR)
    labels=[row for row in read_labels(dataset/"labels"/"test"/photo.with_suffix(".txt").name)
            if row[0] in PIECE_CLASS_IDS]
    if not latency:
        for _ in range(4):
            model.detect(frame,classes=PIECE_CLASS_IDS)
    start=perf_counter()
    boxes=model.detect(frame,classes=PIECE_CLASS_IDS)
    latency.append((perf_counter()-start)*1000)
    if Counter(row[0] for row in labels)==OPENING_PIECES:
        items.append({"image":photo.name,"all_correct":whole_board_matches(boxes,labels,frame.shape)})
payload={
    "pilot_recommendation":a["recommended"],"final_recommendation":b["recommended"],
    "selected_id":winner["id"],"selected_trial":winner,
    "model_sha256":sha256(pick.read_bytes()).hexdigest(),
    "train_images":a["counts"]["train"],"validation_images":a["counts"]["val"],
    "training_scope":"固定拍摄批次的候选组合，先比较输入尺寸和批大小，再训练优胜组合并按验证集选最佳检查点。",
    "test":{"images":len(all_images),"metrics":scores,
            "strict_board_correct":sum(x["all_correct"] for x in items),"strict_board_total":len(items),
            "p50_cpu_ms":float(np.percentile(latency,50)),"p95_cpu_ms":float(np.percentile(latency,95)),
            "complete_boards":items},
}
(final/"held-out-result.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps({k:payload[k] for k in ("selected_id","train_images","test")},ensure_ascii=False),flush=True)

