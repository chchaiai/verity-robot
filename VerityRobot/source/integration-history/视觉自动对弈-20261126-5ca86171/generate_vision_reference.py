from pathlib import Path
from base64 import b64encode
import json,sys
import cv2,numpy as np
from camera_labels import image,anchor_matrix,labels
from snapshot_vision import transform_points, board_footprint_visible

root, src=map(Path,sys.argv[1:])
audit = json.loads((root/"labels-final"/"annotation-audit.json").read_text(encoding="utf8"))["frames"]
seeds=[]
for num in (17, 51, 63, 77, 89, 106, 118, 122, 148):
    row=audit[num-1]
    if row["matrix"] is not None and row["boxes"] == 32:
        seeds.append((row["image"], np.asarray(row["matrix"])))
for num in (1, 10, 32, 63):
    path=src/f"frame_20261125_235841_95fa3d1f_{num:06d}.jpg"
    frame=image(path)
    matrix=anchor_matrix(labels(path.with_suffix(".txt")),frame)
    if matrix is not None:
        seeds.append((path.name,matrix))
if len(seeds)<3:
    raise RuntimeError("three verified views required")
templates=[]
kept=[]
for index,(name,matrix) in enumerate(seeds):
    gray=cv2.cvtColor(image(src/name),cv2.COLOR_BGR2GRAY)
    quad=transform_points(np.linalg.inv(matrix),((0,0),(511,0),(511,511),(0,511)))
    h,w=gray.shape
    if not board_footprint_visible(quad,gray.shape):
        continue
    mask=np.zeros_like(gray)
    cv2.fillConvexPoly(mask,np.round(quad).astype(np.int32),255)
    x,y,width,height=cv2.boundingRect(mask)
    board=cv2.bitwise_and(gray,gray,mask=mask)[y:y+height,x:x+width]
    data=cv2.imencode(".jpg",board,[cv2.IMWRITE_JPEG_QUALITY,84])[1]
    crop_matrix=matrix @ np.float64(((1,0,x),(0,1,y),(0,0,1)))
    templates.append((b64encode(data).decode("ascii"),crop_matrix.tolist()))
    kept.append(name)
out=root/"vision_references.py"
out.write_text('"""Grayscale pose references cropped to the user’s chessboard."""\n\nREFERENCE_JPEGS = (\n'
               + ''.join('    '+repr(item)+',\n' for item in templates)+')\n',encoding="utf8")
(root/"reference-sources.json").write_text(json.dumps(kept,indent=2),encoding="utf8")
print(len(templates),out.stat().st_size,kept)


