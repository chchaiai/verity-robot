"""Train and select on external data and reserve the complete deduplicated owner photo cohort."""
import io
import json
import random
import re
import shutil
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
import yaml
from PIL import Image,ImageDraw,ImageEnhance
from experiment_data import load,save
from prepare_public_chess import box
from train_chess import ROOT,CLASS_NAMES
from tune_chess import sha256,read_labels

PUBLIC=ROOT/"public-data-20261126"
PHYSICAL=PUBLIC/"corpus-physical"
OUT=PUBLIC/"corpus-owner-holdout"
VIKTOR="Viktor ng/Chinese Chess"
WIKI="Immanuel Giel, edited by Karl432 / Wikimedia Commons"
GROUP_V="viktor-ng/chinese-chess-rtpmq/all"
GROUP_W="Karl432/XiangqiPlan"
V_ID=[5,7,2,4,6,3,8,None,12,14,9,11,13,10,15]

def build():
    rng=random.Random(27112026);entries={};tiles=defaultdict(lambda:defaultdict(list))
    def put(split,name,image,labels,meta):
        rel=f"images/{split}/{name}";dst=OUT/rel
        if rel in entries:raise ValueError(rel)
        dst.parent.mkdir(exist_ok=True,parents=True);lab=OUT/"labels"/split/(dst.stem+".txt");lab.parent.mkdir(exist_ok=True,parents=True)
        if isinstance(image,Path):shutil.copyfile(image,dst)
        elif isinstance(image,bytes):dst.write_bytes(image)
        else:image.convert("RGB").save(dst,quality=94)
        if isinstance(labels,Path):shutil.copyfile(labels,lab)
        else:lab.write_text("\n".join(labels)+"\n",encoding="utf8")
        entries[rel]=meta
    # The owner set is allowlisted by its original photo hash and reviewed detection labels.
    policy=load(ROOT/"settings/owner-photo-test.json")
    for row in policy["photos"]:
        path=Path(row["canonical"]);label=Path(row["canonical_label"])
        if sha256(path)!=row["sha256"] or sha256(label)!=row["label_sha256"]:raise ValueError(str(path))
        put("test",path.name,path,label,dict(source="mobile",group="mobile_photos",original=str(path),aliases=row["aliases"],synthetic=False))
    def donor(group,name,im,labels):
        w,h=im.size
        for i,(k,x,y,bw,bh) in enumerate(labels):
            if min(bw*w,bh*h)<24:continue
            bounds=(max(0,round((x-bw/2)*w)),max(0,round((y-bh/2)*h)),min(w,round((x+bw/2)*w)),min(h,round((y+bh/2)*h)))
            tile=im.crop(bounds).convert("RGBA");mask=Image.new("L",tile.size,0)
            ImageDraw.Draw(mask).ellipse((1,1,tile.width-2,tile.height-2),fill=255);tile.putalpha(mask)
            tiles[group][k].append((name,i,tile))
    for rel,meta in load(PHYSICAL/"provenance.json").items():
        f=PHYSICAL/rel;lab=PHYSICAL/rel.replace("images/","labels/",1);lab=lab.with_suffix(".txt")
        if meta["source"]=="nrl-ai/chessai-data":
            put("val",f.name,f,lab,meta)
        if meta["source"]=="Diking2000/genkiarm-chinese-chess":
            put("train",f.name,f,lab,meta)
        if meta["group"]==GROUP_W:
            put("train",f.name,f,lab,dict(meta,source=WIKI))
            wiki=Image.open(f).convert("RGB");wiki_labels=read_labels(lab)
            donor(GROUP_W,f.stem,wiki,wiki_labels)
    supplement=PUBLIC/"GenkiArm-e3e4"
    for rel,meta in load(supplement/"provenance.json").items():
        f=supplement/rel; lab=supplement/"labels"/(f.stem+".txt")
        put("train",f.name,f,lab,dict(meta,synthetic=False))
    accepted={26,27,28,29,31,32,33,34,35}
    with ZipFile(PUBLIC/"实拍来源"/"viktor-ng-chinese-chess-v1.zip") as z:
        for name in sorted(z.namelist()):
            m=re.search(r'Untitled-(\d+)_jpg',name)
            if not m or not name.endswith(".jpg") or int(m[1]) not in accepted:continue
            raw=z.read(name);labels=[];lines=[]
            for line in z.read(name.replace("/images/","/labels/")[:-4]+".txt").decode().splitlines():
                k,*vals=line.split();k=V_ID[int(k)]
                if k is None:continue
                labels.append([k,*map(float,vals)]);lines.append(" ".join([str(k),*vals]))
            if not labels:continue
            stem="viktor_"+m[1].zfill(3)
            put("train",stem+".jpg",raw,lines,dict(group=GROUP_V,source=VIKTOR,original=name,license="CC BY 4.0",synthetic=False))
            donor(GROUP_V,stem,Image.open(io.BytesIO(raw)).convert("RGB"),labels)
    # Remove the pieces from this one public paper-board photo to make a source-specific background.
    ww,wh=wiki.size; mask=np.zeros((wh,ww),np.uint8)
    for _,x,y,bw,bh in wiki_labels:
        cv2.ellipse(mask,(round(x*ww),round(y*wh)),(round(bw*ww/2)+4,round(bh*wh/2)+4),0,0,360,255,-1)
    blank_wiki=Image.fromarray(cv2.inpaint(np.array(wiki),mask,5,cv2.INPAINT_TELEA))
    for group in [GROUP_V,GROUP_W]:
        for i in range(48):
            if group==GROUP_W:
                board=blank_wiki.copy();points=[(round((103-5*y)+(447-103+5*y)*x/8),round(86+43*y+1.5*x)) for y in range(10) for x in range(9)]
                width=41;src=WIKI;license_="CC BY-SA 3.0"
            else:
                board=Image.new("RGB",(660,738),tuple(rng.randrange(lo,hi) for lo,hi in [(202,230),(186,217),(150,192)]))
                pen=ImageDraw.Draw(board);margin=44;gap=71
                points=[(margin+x*gap,margin+y*gap) for y in range(10) for x in range(9)]
                ink=(52,44,38)
                for y in range(10):pen.line((points[y*9],points[y*9+8]),fill=ink,width=2)
                for x in range(9):
                    pen.line((points[x],points[36+x]),fill=ink,width=2);pen.line((points[45+x],points[81+x]),fill=ink,width=2)
                for y in (0,7):
                    pen.line((points[y*9+3],points[(y+2)*9+5]),fill=ink,width=2);pen.line((points[y*9+5],points[(y+2)*9+3]),fill=ink,width=2)
                pen.rectangle((25,24,633,706),outline=ink,width=4);width=60;src=VIKTOR;license_="CC BY 4.0"
            donor_records=[];labels=[];classes=sorted(tiles[group])
            for cell in rng.sample(range(90),rng.randint(13,31)):
                k=rng.choice(classes);nm,j,tile=rng.choice(tiles[group][k]);side=round(width*rng.uniform(.85,1.07))
                piece=tile.resize((side,side),Image.Resampling.LANCZOS).rotate(rng.uniform(-18,18),resample=Image.Resampling.BICUBIC)
                x,y=points[cell];left=x-side//2+rng.randint(-2,2);top=y-side//2+rng.randint(-2,2)
                board.paste(piece,(left,top),piece)
                labels.append(box(k,left,top,left+side,top+side,*board.size));donor_records.append([nm,j])
            board=ImageEnhance.Brightness(board).enhance(rng.uniform(.85,1.12))
            put("train",("wiki_board" if group==GROUP_W else "viktor_board")+f"_{i:03}.jpg",board,labels,
                dict(group=group,source=src,original=donor_records,parents=sorted({n for n,_ in donor_records}),synthetic=True,license=license_))
    save(OUT/"provenance.json",entries)
    save(OUT/"sources.json",dict(label="本轮留出，历史已用",policy_sha256=sha256(ROOT/"settings/owner-photo-test.json"),
        raw_sources=dict(genki="Diking2000/genkiarm-chinese-chess",oblique="Diking2000/genkiarm-chinese-chess-e3e4",photograph=WIKI,
            viktor="viktor-ng/chinese-chess-rtpmq v1",validation="hommoner-oclm2/chinese-chess-jtqlg via nrl-ai"),
        augmentation=dict(seed=27112026,boards_per_source=48),photos=dict(Counter(v["source"] for v in entries.values()))))
    config=dict(path=OUT.as_posix(),train="images/train",val="images/val",test="images/test",names=list(CLASS_NAMES),
        preserve_validation=True,groups="provenance.json",evaluation_scope=policy["evaluation_scope"])
    (OUT/"data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf8")
    print(dict(Counter((k.split("/")[1],v["source"],v["synthetic"]) for k,v in entries.items())))
if __name__=="__main__":build()

