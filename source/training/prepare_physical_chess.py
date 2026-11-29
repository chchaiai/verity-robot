"""Reproduce the appearance-screened, source-grouped chess dataset from archived inputs."""
from pathlib import Path
from zipfile import ZipFile
import json
import io
import os
import re
import hashlib
import shutil
import cv2
import yaml
from PIL import Image
from prepare_public_chess import box
from train_chess import ROOT, CLASS_NAMES
from tune_chess import sha256
from experiment_data import save

PUBLIC=ROOT/"public-data-20261126"
BASE=PUBLIC/"corpus"
DATA=PUBLIC/"corpus-physical"
RAW=PUBLIC/"实拍来源"
GENKI=PUBLIC/"Diking2000-genkiarm"

def build():
    entries={}
    def add(name,data,labels,part,meta):
        rel=f"images/{part}/{name}"
        if rel in entries:raise ValueError(rel)
        image=DATA/rel;label=DATA/"labels"/part/(Path(name).stem+".txt")
        image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(data,Path):
            if image.exists():
                if sha256(image)!=sha256(data):raise ValueError(name+" 输入发生变化")
            else:shutil.copyfile(data,image)
        else:image.write_bytes(data)
        label.write_text(labels.strip()+"\n",encoding="utf8")
        entries[rel]=meta
    for name,r in json.loads((BASE/"provenance.json").read_text(encoding="utf8")).items():
        part="test" if name.startswith("images/test/") else "val" if r["source"]=="mobile" else "train"
        if part!="test" and r["source"] not in ("mobile","camera") and not r["group"].startswith("frame_"):continue
        img=BASE/name;lab=BASE/name.replace("images/","labels/",1)
        add(img.name,img,lab.with_suffix(".txt").read_text(encoding="utf8"),part,r)
    reviewed=json.loads((PUBLIC/"genki-reviewed.json").read_text(encoding="utf8"))
    files={i["path"]:i for i in json.loads((GENKI/"global-files.json").read_text(encoding="utf8"))}
    for index in sorted({v["file"] for v in reviewed.values()}):
        rel=f"videos/observation.images.global/chunk-000/file-{index:03d}.mp4"
        if sha256(GENKI/rel)!=files[rel]["lfs"]["oid"]:raise ValueError("录像 SHA-256 校验失败 "+rel)
        cap=cv2.VideoCapture(str(GENKI/rel),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        for tag,row in sorted(reviewed.items()):
            if row["file"]!=index:continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,row["frame"]);ok,im=cap.read()
            if not ok:raise ValueError(tag)
            left,top,right,bottom=row["crop"]
            cropped=im[top:bottom,left:right]
            labels=[box(k,x-left,y-top,u-left,v-top,right-left,bottom-top) for k,x,y,u,v in row["boxes"]]
            success,jpg=cv2.imencode(".jpg",cropped,[cv2.IMWRITE_JPEG_QUALITY,96])
            if not success:raise ValueError(tag)
            add("genki_"+tag+".jpg",jpg.tobytes(),"\n".join(labels),"train",
                dict(source="Diking2000/genkiarm-chinese-chess",original=rel,group="Diking2000/one-table-global-wrist",
                     episode=row["episode"],frame=row["frame"],crop=row["crop"],license="Apache-2.0",synthetic=False))
        cap.release()
    with ZipFile(RAW/"viktor-ng-chinese-chess-v1.zip") as z:
        name=next(n for n in z.namelist() if "Untitled-35_jpg" in n and n.endswith(".jpg"))
        ids=[5,7,2,4,6,3,8,None,12,14,9,11,13,10,15];lines=[]
        for line in z.read(name.replace("/images/","/labels/")[:-4]+".txt").decode().splitlines():
            k,*coords=line.split()
            if ids[int(k)] is not None:lines.append(" ".join([str(ids[int(k)]),*coords]))
        if len(lines)!=16:raise ValueError("上游标注发生变化")
        add("viktor_035.jpg",z.read(name),"\n".join(lines),"train",dict(source="Viktor ng/Chinese Chess",original=name,
             group="viktor-ng/chinese-chess-rtpmq/all",license="CC BY 4.0",synthetic=False))
    # Native 500px-wide Commons derivative. Centers and radii reviewed on every disc, including both generals.
    rows=[(False,[2,3,4,5,6,5,4,3,2],[(103,85),(146,87),(187,87),(230,88),(275,87),(319,90),(364,92),(407,95),(447,102)],22),
          (False,[7,7],[(136,158),(401,172)],22),(False,[8]*5,[(92,194),(179,200),(266,205),(356,210),(450,215)],22),
          (True,[8]*5,[(74,330),(165,335),(261,335),(356,339),(446,343)],23),
          (True,[7,7],[(117,376),(403,399)],23),
          (True,[2,3,4,5,6,5,4,3,2],[(62,463),(111,467),(158,473),(209,473),(258,474),(307,477),(355,479),(402,479),(449,480)],24)]
    im=RAW/"XiangqiPlan.jpg"
    with Image.open(im) as pil:
        if pil.width!=500:raise ValueError("维基共享原图尺寸变化")
        labels=[box(k+7*red,x-r,y-r,x+r,y+r,*pil.size) for red,ks,points,r in rows for k,(x,y) in zip(ks,points)]
    add("commons_XiangqiPlan.jpg",im,"\n".join(labels),"train",dict(source="Karl432/Wikimedia Commons",original="File:XiangqiPlan.JPG",
        group="Karl432/XiangqiPlan",license="CC BY-SA 3.0",synthetic=False))
    save(DATA/"provenance.json",entries)
    config=dict(path=DATA.as_posix(),train="images/train",val="images/val",test="images/test",
                names=list(CLASS_NAMES),groups="provenance.json",preserve_validation=True)
    (DATA/"data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf8")
    print({part:sum(k.startswith("images/"+part+"/") for k in entries) for part in ("train","val","test")})

if __name__=="__main__":build()
