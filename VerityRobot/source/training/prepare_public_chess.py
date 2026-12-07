"""Build the reviewed 17-class detection corpus from pinned archives and local camera labels."""
import io
import json
import random
import re
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageDraw
import yaml
from train_chess import CLASS_NAMES, ROOT
from tune_chess import sha256

PUBLIC = ROOT / "public-data-20261126"
DATA = PUBLIC / "corpus"
EN = ("Chariot", "Horse", "Elephant", "Advisor", "General", "Cannon", "Soldier")
VI = ("Xe", "Mã", "Tượng", "Sĩ", "Tướng", "Pháo", "Tốt")
NRL = ("xe", "ma", "tuong", "si", "vua", "phao", "tot")
COMMITS = {"nrl-ai/chessai-data":"6fbcacfc9ab9aade3d034ee6e9ecf821d1a9d397",
           "tbn133/chess_detection":"2388262ab8a77f4e142aff93b8d42feebd71f868",
           "TheOne1006/chinese-chess-recognition":"e87e9b18f3f42ec5b12dd449d005197f2394c383",
           "thanhtungtnt/XiangqiSW":"daad10123c83b491ed9e73118dc175346f2220de",
           "liujh168/Pieces":"d78ff1baa12f8ba0c8d6a5fd36be0c74edab09b5"}

def box(cls, x1, y1, x2, y2, w, h):
    x1, x2 = max(0,x1), min(w,x2)
    y1, y2 = max(0,y1), min(h,y2)
    assert x2>x1 and y2>y1
    return f"{cls} {(x1+x2)/(2*w):.7f} {(y1+y2)/(2*h):.7f} {(x2-x1)/w:.7f} {(y2-y1)/h:.7f}"

def build():
    rng = random.Random(26011)
    review = json.loads((PUBLIC/"reviewed-labels.json").read_text(encoding="utf8"))
    entries = {}
    def save(name, data, labels, group, source, original, split="pool", synthetic=False):
        rel = "images/"+split+"/"+name
        assert rel not in entries
        img, lab = DATA/rel, DATA/"labels"/split/(Path(name).stem+".txt")
        img.parent.mkdir(exist_ok=True,parents=True)
        lab.parent.mkdir(exist_ok=True,parents=True)
        img.write_bytes(data)
        lab.write_text(labels if isinstance(labels,str) else "\n".join(labels)+"\n",encoding="utf8")
        entries[rel] = dict(group=group,source=source,original=original,synthetic=synthetic)
    # Past held-out frames and the adjacent older camera recording are excluded in full.
    local = ROOT/"dataset-lrcp-20261126-5ca86171"
    rows = json.loads((local/"sample-manifest.json").read_text(encoding="utf8"))["splits"]["train"]
    for row in rows:
        name=row["name"];img=local/"images/train"/name; lab=local/"labels/train"/(img.stem+".txt")
        if sha256(img)!=row["frame_sha256"] or sha256(lab)!=row["label_sha256"]:
            raise ValueError(f"拍摄快照已变化 {name}")
        save(name,img.read_bytes(),lab.read_text(encoding="utf8"),row["stream"],row["source"],str(img))
    with ZipFile(PUBLIC/"chessai-data.zip") as z:
        prefix=z.namelist()[0]
        for file,red in review["red_shape_indices"].items():
            folder=Path(file).parent.name; f=prefix+file
            data=z.read(f); im=Image.open(io.BytesIO(data))
            meta=json.loads(z.read(f[:-3]+"json"))
            assert im.size==(meta["imageWidth"],meta["imageHeight"])
            labels=[]
            for i,s in enumerate(meta["shapes"]):
                assert s["shape_type"]=="rectangle"
                x,y=zip(*s["points"])
                cls=2+NRL.index(s["label"])+(7 if red=="all" or i in red else 0)
                labels.append(box(cls,min(x),min(y),max(x),max(y),*im.size))
            save("nrl_"+folder+"_"+Path(f).name,data,labels,"nrl/"+folder,"nrl-ai/chessai-data",file,
                 "test" if folder=="data_02" else "pool")
    with ZipFile(PUBLIC/"TheOne1006-pose_data.zip") as z:
        for idx,(f,r) in enumerate(review["pose_grid"].items()):
            data=z.read(f);im=Image.open(io.BytesIO(data))
            (x0,y0),(xr,_),(_,yb),_=r["corners"]
            dx,dy=(xr-x0)/8,(yb-y0)/9
            labels=[]
            for y,line in enumerate(r["rows"]):
                for x,p in re.findall(r"([0-8])([rnbakcpRNBAKCP])",line):
                    cls=2+"rnbakcp".index(p.lower())+7*p.isupper()
                    cx,cy=x0+int(x)*dx,y0+y*dy
                    labels.append(box(cls,cx-.45*dx,cy-.45*dy,cx+.45*dx,cy+.45*dy,*im.size))
            save(f"pose_{idx}.png",data,labels,"theone/js_v2","TheOne1006/chinese-chess-recognition",f)
    for repo in ("chess_detection","XiangqiSW","Pieces"):
        with ZipFile(PUBLIC/(repo+".zip")) as z:
            sprites=[]
            for n in sorted(z.namelist()):
                if repo=="chess_detection" and "/simulate/pieces/" in n and n.endswith(".png"):
                    side,kind=Path(n).stem.split()
                    cls=2+EN.index(kind)+7*(side=="Red")
                elif repo=="XiangqiSW" and "/Piece/" in n and n.endswith(".png"):
                    kind,side=Path(n).stem.split()
                    cls=2+VI.index(kind)+7*(side=="đỏ")
                elif repo=="Pieces" and "/train/" in n and Path(n).suffix.lower() in (".jpg",".png"):
                    ids={"bishop_b":4,"bishop_r":11,"king_b":6,"king_r":13,"pawn_b":8,"panw_r":15}
                    cls=ids.get(Path(n).parent.name)
                    if cls is None: continue
                else: continue
                pic=Image.open(io.BytesIO(z.read(n))).convert("RGBA")
                if repo=="Pieces":
                    alpha=Image.new("L",pic.size);ImageDraw.Draw(alpha).ellipse((0,0,pic.width-1,pic.height-1),fill=255)
                    pic.putalpha(alpha)
                bbox=pic.getchannel("A").getbbox()
                sprites.append((n,cls,pic.crop(bbox)))
            assert len(sprites)>=6
            bg=next((n for n in z.namelist() if n.lower().endswith("/board.jpg")),None)
            for idx in range(20):
                board=(Image.open(io.BytesIO(z.read(bg))).convert("RGB").resize((576,640)) if bg else
                       Image.new("RGB",(576,640),tuple(rng.randrange(130,215) for _ in range(3))))
                labels=[];used=[]
                for cell in rng.sample(range(90),rng.randint(10,26)):
                    n,cls,pic=rng.choice(sprites);side=rng.randint(40,55)
                    tile=pic.resize((side,side),Image.Resampling.LANCZOS)
                    x=cell%9*64+(64-side)//2;y=cell//9*64+(64-side)//2
                    board.paste(tile,(x,y),tile)
                    labels.append(box(cls,x,y,x+side,y+side,*board.size));used.append(n)
                data=io.BytesIO();board.save(data,"JPEG",quality=92)
                save(f"{repo}_{idx:03d}.jpg",data.getvalue(),labels,"rendered/shared-sprites",repo,
                     sorted(set(used)),synthetic=True)
    (DATA/"provenance.json").write_text(json.dumps(entries,ensure_ascii=False,indent=2),encoding="utf8")
    for name, mobile in (("train",False),("val",True)):
        selected=[(DATA/rel).as_posix() for rel,r in entries.items()
                  if rel.startswith("images/pool/") and (r["source"]=="mobile")==mobile]
        (DATA/(name+".txt")).write_text("\n".join(sorted(selected))+"\n",encoding="utf8")
    config=dict(path=DATA.as_posix(),train="train.txt",val="val.txt",test="images/test",
                names=list(CLASS_NAMES),groups="provenance.json")
    (DATA/"data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf8")
    sources=dict(commits=COMMITS,archives={f.name:sha256(f) for f in PUBLIC.glob("*.zip")},
                 pose_download="https://drive.google.com/file/d/1z5iIw3M_cpYW9Wyu33RPszoz0HWsQdiM/view",
                 roboflow_v18="API requires a key; used repository sprites only",
                 pose_reg_demo="The two demo download IDs returned HTTP 404",
                 reviewed=sha256(PUBLIC/"reviewed-labels.json"),synthetic_seed=26011)
    (DATA/"sources.json").write_text(json.dumps(sources,indent=2),encoding="utf8")
    print(DATA,len(entries))

if __name__=="__main__":
    build()

