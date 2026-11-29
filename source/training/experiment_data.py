"""Audit labels and partition connected capture/duplicate groups before model selection."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import cv2
import numpy as np
import yaml
from train_chess import CLASS_NAMES, ROOT, dataset_path
from tune_chess import image_paths, labels_for, read_labels, sha256

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".pending")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def capture(stem):
    stem=re.split(r"\.rf\.|[_-](?:aug(?:ment(?:ed)?)?|flip|crop|rot(?:ate)?|bright|copy)(?:[._\d-]|$)",stem,flags=re.I)[0]
    video=re.fullmatch(r"(frame_\d{8}_\d{6}_[0-9a-f]+)_\d+",stem,re.I)
    if video: return video[1]
    if stem.startswith("微信图片_"): return "mobile_photos"
    video=re.match(r"(video\d+)(?:[-_].*)?$",stem,re.I)
    return video[1] if video else None

def phashes(gray):
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA)
    hashes=[]
    for view in (small,np.fliplr(small)):
        for k in range(4):
            coeff=cv2.dct(np.ascontiguousarray(np.rot90(view,k),dtype=np.float32))[:8,:8].ravel()[1:]
            hashes.append(int.from_bytes(np.packbits(coeff>np.median(coeff)).tobytes(),"big"))
    return hashes

def known_history():
    seen=set(); groups=set(); spent=set(); spent_groups=set()
    for f in (ROOT/"runs").glob("*/dataset-manifest.json"):
        for entries in load(f).values():
            if not isinstance(entries,list): continue
            for row in entries:
                if isinstance(row,dict) and "image_sha256" in row:
                    seen.add(row["image_sha256"])
                    g=capture(Path(row["original_image"]).stem)
                    if g: groups.add(g)
    for f in (ROOT/"runs").glob("*/held-out-result.json"):
        record=f.parent/"tuning-result.json"
        if not record.exists(): continue
        cfg=dataset_path(Path(load(record)["dataset"]))
        data=yaml.safe_load(cfg.read_text(encoding="utf8")); manifest=Path(data.get("path",cfg.parent))/"sample-manifest.json"
        if manifest.exists():
            for row in load(manifest).get("splits",{}).get("test",[]):
                seen.add(row["frame_sha256"]);groups.add(row["stream"])
                spent.add(row["frame_sha256"]);spent_groups.add(row["stream"])
    return seen,groups,spent,spent_groups

def partition(rows, groups, ratios, seed, allowed_last=None):
    """Assign complete groups, balancing image counts and per-class object frequencies."""
    rng=random.Random(seed); keys=sorted(groups); k=len(ratios)
    if len(keys)<k: raise ValueError(f"需要 {k} 个独立采集组，当前只有 {len(keys)} 个。")
    vec={g:np.array([len(groups[g])]+[sum(rows[i]["counts"][c] for i in groups[g]) for c in range(len(CLASS_NAMES))],dtype=float) for g in keys}
    total=sum(vec.values()); present=total>0; targets=np.array(ratios)
    best=None
    for _ in range(min(1500,max(180,len(keys)*30))):
        order=keys[:];rng.shuffle(order); pools=[[] for _ in ratios]; values=np.zeros((k,len(total)))
        for j,g in enumerate(order):
            empty=[i for i,pp in enumerate(pools) if not pp]
            candidates=empty if len(order)-j==len(empty) else list(range(k))
            if allowed_last is not None and g not in allowed_last:
                candidates=[i for i in candidates if i!=k-1]
            if not candidates: break
            def loss(i):
                before=values[i,present]/total[present]-targets[i]
                after=before+vec[g][present]/total[present]
                return float((after@after-before@before)/targets[i])+rng.random()*.02
            slot=min(candidates,key=loss);pools[slot].append(g);values[slot]+=vec[g]
        if sum(map(len,pools))!=len(keys) or any(not p for p in pools): continue
        err=(values[:,present]/total[present]-targets[:,None])**2/targets[:,None]
        cost=float(err.mean()+err[:,0].mean())
        if best is None or cost<best[0]: best=(cost,pools)
    if best is None: raise ValueError("无法分配独立的实拍留出组。")
    return best[1]

def audit(data, output, seed=37):
    cfg=yaml.safe_load(dataset_path(data).read_text(encoding="utf-8-sig"))
    base=(data.parent/cfg.get("path",".")).resolve()
    meta=load(base/cfg["groups"]) if "groups" in cfg else {}
    shuffled=cfg.get("evaluation_scope")=="owner_reshuffled"
    owner_registry=ROOT/"settings"/("owner-shuffled-20261126.json" if shuffled else "owner-only-data.json")
    old=base/"sample-manifest.json"
    if old.exists():
        m=load(old)
        for split,entries in m.get("splits",{}).items():
            for r in entries: meta.setdefault(f"images/{split}/{r['name']}",dict(group=r["stream"],source=r["source"]))
    legacy=load(ROOT/"split.json")["images"] if (ROOT/"split.json").exists() else []
    original={r["sha256"]:r["source"] for r in legacy}
    paths=defaultdict(set)
    for part in ("train","val","test"):
        if cfg.get(part):
            for f in image_paths(cfg[part],base): paths[f].add(part)
    history,old_groups,old_test,old_test_groups=known_history()
    rows=[]; issues=[];edges=[];parent=[]; tags={}; bands=defaultdict(list);exact={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j,why):
        a,b=root(i),root(j)
        if a!=b:
            parent[max(a,b)]=min(a,b);edges.append([i,j,why])
    for path,parts in sorted(paths.items()):
        label=labels_for(path); rel=path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)
        info=meta.get(rel,{})
        try:
            if not label.is_file(): raise ValueError("缺少标注文件")
            labels=read_labels(label)
            if len(labels)!=len(set(labels)):raise ValueError("检测框重复")
            gray=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_GRAYSCALE)
            if gray is None or min(gray.shape)<12:raise ValueError("无法解码或尺寸过小")
            sha=sha256(path); name=Path(original.get(sha,path.name)).stem
            auto=capture(name); group=info.get("group") or auto
            if not group: raise ValueError("缺少采集来源，请在 groups 指定的 JSON 中填写图片的 group")
            signatures=phashes(gray)
            small=cv2.resize(gray,(160,160),interpolation=cv2.INTER_AREA)
            touches=sum(x-w/2<-.002 or y-h/2<-.002 or x+w/2>1.002 or y+h/2>1.002 for _,x,y,w,h in labels)
            if touches: raise ValueError(f"{touches} 个标注框越界")
            counts=Counter(k for k,*_ in labels);i=len(rows);parent.append(i)
            row=dict(path=str(path),label=str(label),sha=sha,label_sha=sha256(label),origin=group,
                     source=info.get("source",group),synthetic=bool(info.get("synthetic")),test="test" in parts,
                     prior=sha in history or group in old_groups or auto in old_groups,
                     phash=f"{signatures[0]:016x}",counts=[counts[c] for c in range(len(CLASS_NAMES))],
                     width=gray.shape[1],height=gray.shape[0],brightness=round(float(small.mean()),1),
                     sharpness=round(float(cv2.Laplacian(small,cv2.CV_32F).var()),1))
            rows.append(row)
            # A changed filename or a transform must not override known parentage.
            parents=info.get("parents",[])
            if isinstance(parents,str):parents=[parents]
            cleanstem=re.split(r"\.rf\.|[_-](?:aug(?:ment(?:ed)?)?|flip|crop|rot(?:ate)?|bright|copy)(?:[._\d-]|$)",path.stem,flags=re.I)[0]
            lineage=["parent:"+str(x).casefold() for x in [path.stem,cleanstem,*parents]]
            inferred=None if shuffled and auto=="mobile_photos" else auto
            for tag in filter(None,[group,inferred,*lineage]):
                if tag in tags:union(i,tags[tag],"capture")
                tags[tag]=i
            if sha in exact:
                j=exact[sha];union(i,j,"identical")
                if rows[j]["label_sha"]!=row["label_sha"] and sorted(read_labels(Path(rows[j]["label"])))!=sorted(labels):
                    issues.append(dict(path=str(path),error="相同图片的标注冲突",fatal=True))
                row["duplicate"]=True
            exact.setdefault(sha,i)
            # Seven disjoint bands guarantee a common band for any <=6 bit difference.
            for h in set(signatures):
                possible=set()
                for b in range(7): possible.update(bands[b,(h>>(b*10))&1023])
                for j,h0 in possible:
                    if (h^h0).bit_count()<=6: union(i,j,"perceptual")
            h0=signatures[0]
            for b in range(7): bands[b,(h0>>(b*10))&1023].append((i,h0))
        except (ValueError,OSError,cv2.error) as exc:
            issues.append(dict(path=str(path),error=str(exc),fatal=True))
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        row["group"]=root(i)
        if not row.get("duplicate"):groups[root(i)].append(i)
    summary=dict(images=len(paths),usable=sum(map(len,groups.values())),groups=len(groups),
                 class_names=CLASS_NAMES,instances=np.sum([r["counts"] for r in rows],axis=0).tolist() if rows else [],
                 issues=issues,counts_by_source=dict(Counter(r["source"] for r in rows)),
                 quality={"empty":sum(not any(r["counts"]) for r in rows),"exact_duplicates":sum(bool(r.get("duplicate")) for r in rows),
                          "low_sharpness_lt_25":sum(r["sharpness"]<25 for r in rows),"extreme_brightness":sum(r["brightness"]<25 or r["brightness"]>230 for r in rows)})
    save(output/"audit.json",dict(summary=summary,rows=rows,group_edges=edges))
    if issues:raise ValueError(f"{len(issues)} 个样本需要核对，详情见 audit.json。")
    declared={r["group"] for r in rows if r["test"]}
    fresh={g for g in groups if all(not r["prior"] and not r["synthetic"] for r in rows if r["group"]==g)}
    owner = shuffled or cfg.get("evaluation_scope") == "owner_only"
    target = owner or cfg.get("evaluation_scope") == "owner_photos_with_prior_exposure"
    if (ROOT/"settings/owner-only-data.json").is_file() and not owner:
        raise ValueError("训练、验证和测试均需使用本人拍摄清单。")
    if owner:
        registry=load(owner_registry)["images"]
        if {r["sha"] for r in rows}!=set(registry) or len(rows)!=len(registry):
            raise ValueError("样本与本人拍摄清单不一致。")
        for row in rows:
            entry=registry[row["sha"]]
            if (row["synthetic"] or row["source"]!=entry["source"] or row["origin"]!=entry["group"]
                    or row["label_sha"]!=entry["label_sha256"] or paths[Path(row["path"])]!={entry["role"]}):
                raise ValueError("样本来源、用途或标注不符 "+row["path"])
    policy_file = owner_registry if shuffled else ROOT/"settings"/"owner-photo-test.json"
    if shuffled and (not cfg.get("preserve_validation") or not declared):
        raise ValueError("缺少重划分测试清单")
    if target and not shuffled:
        if not policy_file.is_file() or not cfg.get("preserve_validation") or not declared:
            raise ValueError("本轮需要预登记的本人照片清单以及独立的训练、验证列表。")
        records = {r["sha256"]:r for r in load(policy_file)["photos"]}
        declared_rows = [r for r in rows if r["test"]]
        if {r["sha"] for r in declared_rows} != set(records) or any(
                r["source"]!="mobile" or r["synthetic"] or records[r["sha"]]["label_sha256"]!=r["label_sha"]
                for r in declared_rows):
            raise ValueError("测试图片或标注未通过本人原图清单校验。")
        if not owner and any(r["source"] in {"mobile","new-camera","older-camera"} for r in rows if not r["test"]):
            raise ValueError("此次开发集只允许使用外部来源。")
    if declared:
        if not target and not declared<=fresh:raise ValueError("指定测试来源与历史实验或合成训练素材重叠，需要新的独立测试组。")
        test=sorted(declared);dev={g:ids for g,ids in groups.items() if g not in declared}
    else:
        dev_keys,test=partition(rows,groups,[.84,.16],seed,fresh)
        dev={g:groups[g] for g in dev_keys}
    if not owner and any(rows[i]["sha"] in old_test or rows[i]["origin"] in old_test_groups for ids_ in dev.values() for i in ids_):
        raise ValueError("开发集包含已登记的历史测试来源，请移出整组后重新审计。")
    real={g for g,ids in dev.items() if all(not rows[i]["synthetic"] for i in ids)}
    if cfg.get("preserve_validation"):
        roles = {g: set().union(*(paths[Path(rows[i]["path"])] for i,r in enumerate(rows) if r["group"] == g)) for g in groups}
        if any(len(parts) != 1 for parts in roles.values()):
            raise ValueError("预定划分存在同源、增强或相似图片跨集合，请移入同一个集合。")
        val = sorted(g for g in dev if roles[g] == {"val"})
        train = sorted(set(dev) - set(val))
        if not val or not set(val) <= real:
            raise ValueError("预定验证集需要独立实拍来源。")
    else:
        train,val=partition(rows,dev,[.80,.20],seed+1,real)
    k=min(5,max(2,len(train)//3),len(train))
    if k<2 and (not owner or not train):raise ValueError("留出验证和测试来源后，训练集不足两组。")
    folds=partition(rows,{g:dev[g] for g in train},[1/k]*k,seed+2) if k>=2 else []
    def ids(gs):return sorted(i for g in gs for i in groups[g])
    plan=dict(train=ids(train),val=ids(val),test=ids(test),folds=[ids(f) for f in folds],
              group_sets=dict(train=train,val=val,test=test,folds=folds),seed=seed)
    if target:
        plan["evaluation_scope"]=cfg["evaluation_scope"]
        if owner: plan["ownership_sha256"]=sha256(owner_registry)
        plan["test_policy_sha256"]=sha256(policy_file)
        summary["historical_test_exposure"]=True
        save(output/"audit.json",dict(summary=summary,rows=rows,group_edges=edges))
    save(output/"split.json",plan)
    return rows,plan,summary

