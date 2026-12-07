"""Publish checked labels and freeze a recording-level training, validation, and test split."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import yaml


sources, annotation, dataset, project = map(Path,sys.argv[1:])
sys.path.insert(0,str(project))
from tune_chess import CLASS_NAMES, OPENING_PIECES, read_labels

audit = json.loads((annotation/"annotation-audit.json").read_text(encoding="utf8"))
current_classes = (sources/"classes.txt").read_text(encoding="utf-8-sig").splitlines()
if current_classes != list(CLASS_NAMES):
    raise ValueError("LabelImg 类别顺序与训练配置不符")
if dataset.exists():
    raise FileExistsError(dataset)

for split in ("train", "val", "test"):
    (dataset/"images"/split).mkdir(parents=True)
    (dataset/"labels"/split).mkdir(parents=True)

records = {}
unique = {}
fixed = {name:[] for name in ("train","val","test")}
stats = Counter()
complete = []
published = []


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def place(photo, label, split, kind):
    label_data = read_labels(label)
    if label_data and any(
        min(x-w/2,y-h/2)<-.006 or max(x+w/2,y+h/2)>1.006
        for _,x,y,w,h in label_data
    ):
        stats[f"out_of_frame/{kind}"]+=1
        return
    if not label_data and kind != "older-test-background":
        stats[f"no_labels/{kind}"]+=1
        return
    digest = hashfile(photo)
    if digest in unique:
        stats[f"duplicate/{kind}"]+=1
        return
    unique[digest] = str(photo)
    image_dir = dataset/"images"/split
    label_dir = dataset/"labels"/split
    shutil.copyfile(photo,image_dir/photo.name)
    shutil.copyfile(label,label_dir/label.name)
    tag = photo.stem.rsplit("_",1)[0] if photo.stem.startswith("frame_") else "mobile_photos"
    fixed[split].append({"name":photo.name,"stream":tag,"source":kind,
                         "frame_sha256":digest,"label_sha256":hashfile(label),"boxes":len(label_data)})
    stats[split+"/"+kind]+=1
    if split == "val" and Counter(t[0] for t in label_data if 2 <= t[0] < 16) == OPENING_PIECES:
        complete.append((image_dir/photo.name).relative_to(dataset).as_posix())


for row in audit["frames"]:
    photo = sources/row["image"]
    if hashfile(photo) != row["source_sha256"]:
        raise ValueError("照片自标注后被修改 "+photo.name)
    kind = "new-camera"
    real_label = photo.with_suffix(".txt")
    draft = annotation/"labels"/real_label.name
    if row["status"] not in ("verified","manual_checked","existing"):
        if not real_label.exists():
            stats["held_for_review"]+=1
            continue
        existing = read_labels(real_label)
        if not existing:
            stats["held_for_review"]+=1
            continue
        kind = "new-camera-existing"
    elif not real_label.exists():
        fixed_rows = read_labels(draft)
        if len(fixed_rows) != row["boxes"]:
            raise ValueError("标注数量改变 "+photo.name)
        try:
            with real_label.open("x",encoding="utf8") as label:
                label.write(draft.read_text(encoding="utf8"))
            published.append(real_label.name)
        except FileExistsError:
            pass
    place(photo,real_label,"train",kind)

for photo in sorted(sources.glob("*.jpg")):
    if photo.stem.startswith("frame_20261125_235841_"):
        split, kind = "val", "older-camera"
    elif photo.stem.startswith("frame_20261126_000130_"):
        split, kind = "test", "older-camera"
    elif not photo.stem.startswith("frame_"):
        split,kind = "train","mobile"
    else:
        continue
    sidecar = photo.with_suffix(".txt")
    if not sidecar.exists():
        stats[f"missing_labels/{kind}"]+=1
        continue
    if split == "test" and not read_labels(sidecar):
        kind = "older-test-background"
    place(photo,sidecar,split,kind)

new = sum(item["source"].startswith("new-camera") for item in fixed["train"])
if not (new >= 70 and len(complete) >= 25 and fixed["test"]):
    raise RuntimeError("数据数量异常 "+repr(stats))

config = {"path":dataset.as_posix(),"train":"images/train","val":"images/val","test":"images/test",
          "nc":len(CLASS_NAMES),"names":list(CLASS_NAMES),"full_board_val":complete}
(dataset/"data.yaml").write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True),encoding="utf8")
(dataset/"sample-manifest.json").write_text(
    json.dumps({"counts":dict(stats),"splits":fixed,"new_labels_written":published,
                "complete_val":len(complete),"configuration":config}, ensure_ascii=False,indent=2),
    encoding="utf8"
)
print(json.dumps({"counts":dict(stats),"splits":{k:len(v) for k,v in fixed.items()},
                  "full_val":len(complete),"new_labels_written":len(published)},ensure_ascii=False),flush=True)

