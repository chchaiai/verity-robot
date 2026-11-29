import json, sys
from pathlib import Path
from collections import Counter
from itertools import chain
import cv2, numpy as np
from camera_labels import (
    EXPECTED, LABEL_TO_PIECE, OUTLINE, anchor_matrix, bounds_on_frame, features,
    find_disc, grid_point, image, labels, measure, nearest_square, normalize_scores,
    registered_matrix, to_yolo, write_preview
)
from snapshot_vision import CIRCLE_X, CIRCLE_Y, SQUARE_SIZE, rectify, transform_points

root, images, source, integration, model_file = map(Path,sys.argv[1:])
sys.path.insert(0,str(integration))
from yolo26_detector import Yolo26Detector
model=Yolo26Detector(model_file)
out=root/"labels-final"
(out/"labels").mkdir(parents=True,exist_ok=False)
audit=json.loads((source/"annotation-audit.json").read_text(encoding="utf8"))["frames"]
sift=cv2.SIFT_create(nfeatures=950,contrastThreshold=.012)
cv2.setNumThreads(2)
matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=50))
anchors=[]
for number,row in enumerate(audit):
    if row["matrix"] is None or row["boxes"] < 15 or row["registered_class_matches"] < 12:
        continue
    if number % 2 and row["status"] == "verified":
        continue
    frame=image(images/row["image"])
    matrix=np.asarray(row["matrix"],dtype=float)
    mask=np.zeros(frame.shape[:2],dtype=np.uint8)
    cv2.fillConvexPoly(mask,np.int32(transform_points(np.linalg.inv(matrix),OUTLINE)),255)
    keys,desc=features(frame,sift,mask)
    if desc is not None:
        anchors.append((number,(keys,desc,matrix)))
for p in sorted(images.glob("frame_20261125_235841*.jpg"))[::5]:
    frame=image(p); matrix=anchor_matrix(labels(p.with_suffix(".txt")),frame)
    if matrix is not None:
        anchors.append((-30,(*features(frame,sift),matrix)))

def predictions(frame, rotations):
    h,w=frame.shape[:2]
    lookup=tuple(LABEL_TO_PIECE)
    names=(cv2.ROTATE_90_CLOCKWISE,cv2.ROTATE_180,cv2.ROTATE_90_COUNTERCLOCKWISE)
    trans=(
        lambda a,b,c,d:(b,h-1-c,d,h-1-a),
        lambda a,b,c,d:(w-1-c,h-1-d,w-1-a,h-1-b),
        lambda a,b,c,d:(w-1-d,a,w-1-b,c),
    )
    raw=model.detect(frame,conf_threshold=.145,classes=lookup)
    results=[raw]
    if rotations:
        for angle,convert in zip(names,trans):
            found=model.detect(cv2.rotate(frame,angle),conf_threshold=.16,classes=lookup)
            for row in found:
                row[:4]=convert(*row[:4])
            results.append(found)
    return np.concatenate(results)

def infer(frame,matrix,detect):
    im=rectify(frame,matrix)
    inv=np.linalg.inv(matrix)
    good,bad=normalize_scores(detect,matrix)
    missing=[]; data=[]
    for square,kind in EXPECTED.items():
        x,y=grid_point(square)
        test=transform_points(inv,[(x + t*SQUARE_SIZE*.45,y+u*SQUARE_SIZE*.45) for t,u in zip(CIRCLE_X,CIRCLE_Y)])
        if bounds_on_frame((*test.min(axis=0),*test.max(axis=0)),frame.shape) is None:
            continue
        hit=good.get(square)
        wrong=bad.get(square)
        disc=find_disc(im,(x,y),max_distance=.44,min_support=.31)
        box=None
        if hit is not None and hit[4] >= .24:
            box=bounds_on_frame(hit[:4],frame.shape)
        if box is None and disc:
            rim=transform_points(inv,np.column_stack((disc.x+disc.radius*CIRCLE_X,disc.y+disc.radius*CIRCLE_Y)))
            box=bounds_on_frame((*rim.min(axis=0),*rim.max(axis=0)),frame.shape)
        if box is None and wrong is not None and wrong[4] > .4:
            actual=transform_points(matrix,((wrong[:2]+wrong[2:4])/2,))[0]
            if np.linalg.norm(actual-(x,y)) < .28*SQUARE_SIZE:
                box=bounds_on_frame(wrong[:4],frame.shape)
        if box is None:
            missing.append((square, (float(x),float(y))))
        else:
            data.append(to_yolo(box, kind, frame.shape))
    return data,missing,len(good),len(bad)

notes=[]
for num,row in enumerate(audit):
    frame=image(images/row["image"])
    old=labels(source/"labels"/Path(row["image"]).with_suffix(".txt").name)
    if row["status"] == "verified":
        data=old
    else:
        hits=predictions(frame, True)
        target=features(frame,sift)
        candidates=[]
        if row["matrix"] is not None:
            candidates.append((42.0,np.asarray(row["matrix"],dtype=float)))
        close=sorted(anchors,key=lambda p:abs(num-p[0]))[:16]
        close+=anchors[::8]
        for _,anchor in close:
            detected=registered_matrix(anchor,target,matcher,frame.shape)
            if detected is not None:
                candidates.append(detected)
        ranked=[]
        for score,matrix in candidates:
            good,bad=normalize_scores(hits,matrix)
            ranked.append((len(good)-.34*len(bad)+min(score/18,4),score,matrix))
        best=None
        for _,score,matrix in sorted(ranked,key=lambda x:x[:2],reverse=True)[:6]:
            new,miss,yes,no=infer(frame,matrix,hits)
            if len(new) < max(6,len(old)) or yes < 4 or yes < no*.55:
                continue
            weight=(len(miss)==0,len(new),yes-no*.3,score)
            if best is None or weight > best[0]:
                best=(weight,new,miss,yes,matrix)
        if best:
            _,data,miss,yes,matrix=best
            row["matrix"]=matrix.tolist()
            row["unconfirmed"]=[item[0] for item in miss]
            row["registered_class_matches"]=yes
            row["boxes"]=len(data)
            row["status"]="verified" if (not miss and yes >= min(12,len(data)*.54)) else "review"
            row["refined"]=True
        else:
            data=old
    if data:
        label=out/"labels"/Path(row["image"]).with_suffix(".txt").name
        with label.open("x",encoding="utf8") as f:
            for c,x,y,w,h in data:
                f.write(f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n")
    notes.append(row)
    if len(notes)%25==0:
        print(len(notes),dict(Counter(r["status"] for r in notes)),flush=True)
summary=dict(Counter(r["status"] for r in notes))
(root/"labels-final"/"annotation-audit.json").write_text(
    json.dumps(dict(counts=summary,frames=notes),ensure_ascii=False,indent=2),encoding="utf8")
write_preview(notes,images,out)
print(summary,flush=True)

