"""Build the explicitly requested shuffle from the local originals and capture timestamps."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from itertools import product
import random, shutil
import cv2, numpy as np, yaml
from PIL import Image
from experiment_data import load,save,phashes
from train_chess import ROOT,CLASS_NAMES
from tune_chess import sha256,read_labels

RAW=Path("G:/chess_trainset")
DATA=ROOT/"dataset-owner-shuffled-20261126"
REGISTRY=ROOT/"settings/owner-shuffled-20261126.json"
SEED=20261126

def build():
    captures=[];aliases=defaultdict(list);known={};stamp=None
    photos=[]
    for f in sorted(RAW.glob("*.jpg")):
        if f.name.startswith("微信图片_"):
            with Image.open(f) as im: when=im.getexif().get_ifd(34665)[36867]
            photos.append((datetime.strptime(when,"%Y:%m:%d %H:%M:%S"),f))
        elif f.name.startswith(("frame_20261125_235841_95fa3d1f_","frame_20261126_000130_52443308_")):captures.append((f,"camera-midnight","camera"))
        elif f.name.startswith("frame_20261126_015300_241a519d_"):captures.append((f,"camera-0153","camera"))
        else:raise ValueError(f)
    for when,f in sorted(photos):
        if stamp is None or (when-stamp).total_seconds()>120:session="mobile-"+when.strftime("%Y%m%d-%H%M%S")
        captures.append((f,session,"mobile"));stamp=when
    groups={g:g for _,g,_ in captures}
    def group(g):
        while groups[g]!=g:g=groups[g]
        return g
    def connect(a,b):
        a,b=sorted((group(a),group(b)));groups[b]=a
    fingerprint=[];edges=[]
    for f,g,source in captures:
        key=sha256(f);labels=read_labels(f.with_suffix(".txt"));aliases[key].append(str(f))
        if key in known:
            old=known[key]
            if sorted(labels)!=sorted(read_labels(Path(old["original"]).with_suffix(".txt"))):raise ValueError(f)
            connect(g,old["capture"]);continue
        gray=cv2.imdecode(np.fromfile(str(f),np.uint8),cv2.IMREAD_GRAYSCALE)
        sigs=phashes(gray)
        for other,og,oh in fingerprint:
            if group(g)!=group(og) and min((s^oh).bit_count() for s in sigs)<=6:
                edges.append([f.name,other]);connect(g,og)
        fingerprint.append((f.name,g,sigs[0]));cnt=Counter(c for c,*_ in labels)
        if len(labels)!=len(set(labels)):raise ValueError(f)
        known[key]=dict(original=str(f),capture=g,source=source,label_sha256=sha256(f.with_suffix(".txt")),counts=[cnt[c] for c in range(len(CLASS_NAMES))])
    ids=sorted({group(r["capture"]) for r in known.values()});n=len(known)
    rng=random.Random(SEED);rng.shuffle(ids); options=list(product(range(3),repeat=len(ids)));rng.shuffle(options)
    features={g:sum((np.array([1,int(r["source"]=="camera"),int(r["source"]=="mobile"),*r["counts"]]) for r in known.values() if group(r["capture"])==g),np.zeros(3+len(CLASS_NAMES))) for g in ids}
    total=sum(features.values());active=total[3:]>0;ratios=np.array([.70,.15,.15]);best=None
    for ass in options:
        if set(ass)!={0,1,2}:continue
        m=np.array([sum((features[g] for g,k in zip(ids,ass) if k==i),np.zeros_like(total)) for i in range(3)])
        if min(m[:,0])<max(12,.05*n) or min(m[0,1:3])<=0 or (m[:,3:][:,active]==0).any():continue
        deviations=(m[:,total>0]/total[total>0]-ratios[:,None])**2
        cost=deviations[:,0].mean()+deviations[:,1:3].mean()+deviations[:,3:].mean()
        if best is None or cost<best[0]-1e-12:best=(cost,ass)
    if best is None:raise ValueError("现有组无法得到包含全部棋子类别的三组划分")
    roles={g:["train","val","test"][k] for g,k in zip(ids,best[1])};meta={}
    for key,row in known.items():
        g=group(row["capture"]);role=roles[g];f=Path(row["original"]);row.update(role=role,group=g,aliases=aliases[key]);rel=Path("images")/role/f.name
        for src,dst,h in ((f,DATA/rel,key),(f.with_suffix(".txt"),DATA/"labels"/role/f.with_suffix(".txt").name,row["label_sha256"])):
            dst.parent.mkdir(exist_ok=True,parents=True)
            if not dst.exists():shutil.copyfile(src,dst)
            if sha256(dst)!=h:raise ValueError(dst)
        meta[rel.as_posix()]=dict(group=g,source=row["source"],original=str(f),synthetic=False)
    record=dict(seed=SEED,raw_files=len(captures),images=known,group_roles=roles,near_duplicate_group_edges=edges,
                target_ratio=ratios.tolist(),history="new split of historically exposed owner originals; scratch initialization")
    if REGISTRY.exists() and load(REGISTRY)!=record:raise ValueError("已封存的划分发生变化")
    save(REGISTRY,record);save(DATA/"groups.json",meta)
    (DATA/"data.yaml").write_text(yaml.safe_dump(dict(path=str(DATA),train="images/train",val="images/val",test="images/test",names=list(CLASS_NAMES),groups="groups.json",preserve_validation=True,evaluation_scope="owner_reshuffled"),allow_unicode=True,sort_keys=False),encoding="utf8")
    print(dict(Counter(r["role"] for r in known.values())),roles,edges)
if __name__=="__main__":build()

