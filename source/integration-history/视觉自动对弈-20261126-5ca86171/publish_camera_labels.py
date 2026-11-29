"""Publish the verified per-frame annotation audit with the additional cropped frames."""
import json,sys
from pathlib import Path
from hashlib import sha256
from collections import Counter
import shutil

from camera_labels import EXPECTED, image, bounds_on_frame, to_yolo, labels, write_preview


root,data,out=map(Path,sys.argv[1:])
known=root/"labels-final"
pending=root/"manual-label-review-v2"
base=json.loads((known/"annotation-audit.json").read_text(encoding="utf8"))["frames"]
review=json.loads((pending/"manual-audit.json").read_text(encoding="utf8"))
manual_points_3=[
    ("a6",138,271,77,64),("c6",295,184,72,61),("e6",429,116,68,57),
    ("g6",543,57,64,56),("b7",256,285,78,66),("h7",628,64,62,51),
    ("a9",271,472,91,70),("b9",334,405,85,69),("c9",430,338,82,69),
    ("d9",514,292,81,65),("e9",577,244,77,64),("f9",633,209,75,62),
    ("a3",53,120,67,61),("c3",178,73,65,58),("e3",317,17,62,51),("b2",86,69,62,57),
]
with_validation={r["image"]: r for r in review}
out.mkdir(exist_ok=False)
(out/"labels").mkdir()
published=[]
overlays=[]
for row in base:
    name=row["image"]
    origin=data/name
    if sha256(origin.read_bytes()).hexdigest() != row["source_sha256"]:
        raise RuntimeError("The annotated photograph changed: "+name)
    label=origin.with_suffix(".txt")
    manual=with_validation.get(name)
    if manual:
        number=int(origin.stem.rsplit("_",1)[1])
        content=labels(pending/"labels"/label.name)
        if number in (6,7,8,9,10,11):
            content=[r for r in content if r[0] < 9]
        if number == 3:
            shape=image(origin).shape
            content=[]
            for code,x,y,w,h in manual_points_3:
                b=bounds_on_frame((x-w/2,y-h/2,x+w/2,y+h/2),shape)
                if b is not None:
                    content.append(to_yolo(b,EXPECTED[ord(code[0])-97,int(code[1])],shape))
            manual["manually_corrected"]=True
        if not content:
            raise RuntimeError("missing annotation for "+name)
        if not label.exists():
            try:
                with label.open("x",encoding="utf8") as target:
                    target.write("".join(f"{cls} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n" for cls,x,y,w,h in content))
                published.append(label.name)
            except FileExistsError:
                pass
        row.update(manual)
        row["reason_kept_out_of_training"]="裁切、运动模糊或严重反光"
    shutil.copyfile(label,out/"labels"/label.name)
    row["boxes"]=len(labels(label))
    row["label_sha256"]=sha256(label.read_bytes()).hexdigest()
    row["training_eligible"]=manual is None
    if manual:
        overlays.append(row)
(out/"annotation-audit.json").write_text(json.dumps(
    {"folder":str(data),"images":len(base),"boxes":sum(r["boxes"] for r in base),
     "counts":dict(Counter(r["status"] for r in base)),"manual_publish_count":len(published),
     "frames":base},ensure_ascii=False,indent=2),encoding="utf8")
write_preview(overlays,data,out)
print(len(base),sum(r["boxes"] for r in base),len(published),flush=True)

