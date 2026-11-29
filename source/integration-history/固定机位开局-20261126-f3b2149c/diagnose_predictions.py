"""Recompute confidence-0.25 raw loss by geometry, class, box and count."""
from collections import Counter
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

project, run, dataset, model_path, stage = map(Path,sys.argv[1:])
sys.path[:0]=[str(project/"integration"),str(project)]
from yolo26_detector import Yolo26Detector,PIECE_CLASS_IDS,CLASS_NAMES
from tune_chess import read_labels,OPENING_PIECES
from tune_trial import whole_board_matches

tested = json.loads((run/"packaged-runtime.json").read_text(encoding="utf8"))
expected_path=Path(dataset/"images")
images=sorted((expected_path/"test").glob("*.jpg"))
validation=sorted((expected_path/"val").glob("*.jpg"))
decoder=Yolo26Detector(model_path)
cv2.setNumThreads(2)

def pair_iou(a,b):
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(axis=2)
    union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]-inter
    return inter/np.maximum(union,1e-6)

def maximum_pairs(iou,accepted):
    i,j=linear_sum_assignment(accepted.astype(float)*100+iou*.01,maximize=True)
    return [(int(x),int(y)) for x,y in zip(i,j) if accepted[x,y]]

def analyze(photo,split):
    rgb=cv2.imdecode(np.fromfile(photo,dtype=np.uint8),cv2.IMREAD_COLOR)
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    labels=[entry for entry in read_labels(dataset/"labels"/split/photo.with_suffix(".txt").name) if entry[0] in PIECE_CLASS_IDS]
    found=decoder.detect(rgb,conf_threshold=.25,classes=PIECE_CLASS_IDS)
    truths=np.asarray(labels,dtype=float).reshape(-1,5)
    cx=truths[:,1:3]*[w,h]
    rr=truths[:,3:5]*[w/2,h/2]
    boxes=np.column_stack((cx-rr,cx+rr)).clip(0,[w,h,w,h])
    iou=pair_iou(boxes,found[:,:4])
    eq=truths[:,0,None]==found[None,:,5]
    geometry=maximum_pairs(iou,iou>=.5)
    strict=maximum_pairs(iou,(iou>=.5)&eq)
    loose=maximum_pairs(iou,(iou>=.3)&eq)
    geom_wrong=[{"expected":CLASS_NAMES[int(truths[i,0])],"observed":CLASS_NAMES[int(found[j,5])]} 
                 for i,j in geometry if not eq[i,j]]
    proper={j for i,j in geometry}
    overlap=np.max(iou,axis=0) if len(truths) else np.zeros(len(found))
    repeats=[j for j in range(len(found)) if j not in proper and overlap[j]>=.5]
    if len(found):
        centers=(found[:,:2]+found[:,2:4])/2
    if len(truths):
        area=boxes[...,:2].min(axis=0),boxes[...,2:].max(axis=0)
        x0,y0,x1,y1=map(int,np.r_[area[0],area[1]])
        crop=gray[y0:max(y0+1,y1),x0:max(x0+1,x1)]
        shadow=float(np.percentile(crop,92)-np.percentile(crop,12))
    else:
        shadow=float(np.percentile(gray,92)-np.percentile(gray,12))
    return {
       "file":photo.name,"truth":len(truths),"detections":len(found),
       "strict_iou_and_class_pairs":len(strict),"geometry_iou_pairs":len(geometry),
       "class_iou30_pairs":len(loose),"wrong_class_when_box_overlaps":geom_wrong,
       "overlapping_unassigned_predictions":len(repeats),
       "unmatched_nonduplicate_boxes":len(found)-len(geometry)-len(repeats),
       "median_annotated_width_px":float(np.median(rr[:,0])*2) if len(rr) else None,
       "median_annotated_height_px":float(np.median(rr[:,1])*2) if len(rr) else None,
       "contrast_luma_percentiles":shadow,
       "opening":Counter(t[0] for t in labels)==OPENING_PIECES,
       "strict":whole_board_matches(found,labels,rgb.shape),
       "label_boxes":boxes.tolist(),"predictions":found.tolist(),
    }

val=[analyze(photo,"val") for photo in validation]
test=[analyze(photo,"test") for photo in images]
for x in test:
    if x["opening"]:
        reference=next(y for y in tested["opening_replay"]["test"]["frames"] if y["file"]==x["file"])
        note={k:v for k,v in x.items() if k not in("label_boxes","predictions")}
        note["pose_count"]=reference["pose_count"]
        note["opening_verified"]=reference["opening_verified"]
        print(json.dumps(note,ensure_ascii=False),flush=True)
def summarize(rows):
    heads=("strict_iou_and_class_pairs","geometry_iou_pairs","class_iou30_pairs","median_annotated_width_px",
           "median_annotated_height_px","contrast_luma_percentiles")
    return {"count":len(rows),"opening":sum(x["opening"] for x in rows),"median":{
        h:float(np.median([x[h] for x in rows if x[h] is not None])) for h in heads},
        "pairs":sum(x["strict_iou_and_class_pairs"] for x in rows),
        "truth":sum(x["truth"] for x in rows)}
summary={"val":summarize(val),"test":summarize(test)}
print(json.dumps(summary,ensure_ascii=False),flush=True)
(stage/"diagnosis.json").write_text(json.dumps({"summary":summary,"val":val,"test":test},indent=2),encoding="utf8")

