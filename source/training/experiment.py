"""Run or resume a grouped YOLO experiment from the desktop window or CLI."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import sys
import yaml
from train_chess import CLASS_NAMES,ROOT,exclusive_training
from tune_chess import emit,EVENT,RESULT,sha256
from experiment_data import audit,digest,load,save
from experiment_fit import atomic_copy,fit,Paused
from experiment_metrics import evaluate,export_check,predict

def make_plan(rows,split,hardware,limits=None):
    count=len(split["train"]);free=hardware["free_mib"];k=len(split["folds"])
    owner=split.get("evaluation_scope")=="owner_only"
    if split.get("evaluation_scope")=="owner_reshuffled" and not limits:
        base=dict(model="yolo26n",optimizer="AdamW",lr0=.002,batch=5,imgsz=640,weight_decay=.0007)
        recipes=["light","quarter-turn","quarter-turn+exposure"]
        configs={f"C{i:02}":dict(base,augment=aug) for i,aug in enumerate(recipes,1)}
        return dict(initialization="scratch",selection_method="group_kfold",grid={**{k:[v] for k,v in base.items()},"augment":recipes},
            candidates=configs,feasible_grid=3,budgets=[6,14],retain=2,finalists=2,seeds=[37,103],refit_seed=37,
            horizon=48,patience=14,folds=k,control="C01",objective="Retain the control and highest ranked rotation recipe. On validation rank by 0.6 mAP50-95 + 0.4 F1, penalizing seed variability.",
            ap="101 recall points at IoU .50:.05:.95")
    owner=owner or split.get("evaluation_scope")=="owner_reshuffled"
    names=["yolo26n","yolo26s"] if owner else [n for n in ("yolo26n","yolo26s") if (ROOT/"assets"/(n+".pt")).is_file()]
    if not names:raise ValueError("未找到 YOLO26 初始权重")
    sizes=[480,640] if free>=2800 else [384,480]
    batch=max(2,min(12,2*int(free/1300))) if free else 2
    axes={"model":names,"optimizer":["AdamW","SGD"],"lr0":[.0006,.002,.009],
          "batch":[max(1,batch//2),batch],"imgsz":sizes,"weight_decay":[.0002,.0007],
          "augment":["light","lighting+scale"]}
    limits=limits or {}
    if limits.get("batches"):
        axes["batch"]=list(dict.fromkeys(batch if b=="auto" else b for b in limits["batches"]))
    if limits.get("sizes"):axes["imgsz"]=limits["sizes"]
    pool=[dict(zip(axes,vals)) for vals in itertools.product(*axes.values())]
    pool=[x for x in pool if not (x["lr0"]==.009 and x["optimizer"]=="AdamW" or x["lr0"]==.0006 and x["optimizer"]=="SGD")]
    rng=random.Random(73);rng.shuffle(pool);selected=[];covered=Counter()
    n=max(4,min(8,round(1100/max(count,1)))) if free else 4
    if owner and k==0: n=min(n,4)
    # Greedy marginal coverage of the discrete grid, including pair combinations.
    def features(c):
        return [tuple(items) for size in (1,2) for items in itertools.combinations(c.items(),size)]
    while len(selected)<min(n,len(pool)+len(selected)):
        pick=max(pool,key=lambda c:sum((4 if len(f)==1 else 1)/(1+covered[f]) for f in features(c)))
        selected.append(pick);pool.remove(pick);covered.update(features(pick))
    first=max(3,min(6,math.ceil(32*batch/count)))
    top=max(2,math.ceil(len(selected)/2))
    horizon=max(12,min(32,math.ceil(620*batch/count)))
    if limits.get("epochs"):horizon=max(limits["epochs"])
    first=min(first,horizon)
    if owner and k==0 and not limits.get("epochs"):
        horizon=36
    return dict(initialization="scratch" if owner else "pretrained", selection_method="heldout" if k==0 else "group_kfold",grid=axes,candidates={f"C{i:02}":v for i,v in enumerate(selected,1)},feasible_grid=len(pool)+len(selected),
                budgets=[first,min(horizon,first*3)],finalists=min(2,top),seeds=[37,103],refit_seed=37,
                horizon=horizon,patience=limits.get("patience") or max(4,horizon//3),folds=k,retain=top,
                objective="Validation mAP50-95; compare finalists across seeds using mean minus 0.15 x sample SD." if k==0 else "CV mean mAP50-95 minus 0.15 x sample SD; validation follows the same rule across seeds, then F1 and latency.",
                ap="AP over 101 recall points at IoU .50:.05:.95; operating P/R/F1 are micro averages at IoU .50.")

def data_view(folder,name,snapshot,ids,valid):
    root=folder/"views";root.mkdir(exist_ok=True)
    for suffix,subset in (("train",ids),("val",valid)):
        (root/f"{name}-{suffix}.txt").write_text("".join(str(snapshot[i]["path"])+"\n" for i in subset),encoding="utf8")
    f=root/(name+".yaml")
    f.write_text(yaml.safe_dump(dict(path=str(root),train=f"{name}-train.txt",val=f"{name}-val.txt",names=list(CLASS_NAMES))),encoding="utf8")
    return f

def stats(values):
    return dict(mean=statistics.mean(values),sd=statistics.stdev(values) if len(values)>1 else 0.)

def ledger_check(folder,rows,split,claim=False):
    ledger=ROOT/"runs"/"holdout-ledger";ledger.mkdir(exist_ok=True)
    wanted={rows[i]["sha"] for i in split["test"]}
    sources={rows[i]["origin"] for i in split["test"]}
    development={rows[i]["sha"] for i in split["train"]+split["val"]}
    dev_groups={rows[i]["origin"] for i in split["train"]+split["val"]}
    held_hashes={int(rows[i]["phash"],16) for i in split["test"]}
    policy_file=ROOT/"settings"/"owner-photo-test.json"
    shuffled=split.get("evaluation_scope")=="owner_reshuffled"
    owner_registry=ROOT/"settings"/("owner-shuffled-20261126.json" if shuffled else "owner-only-data.json")
    owner=shuffled or split.get("evaluation_scope")=="owner_only"
    target=owner or split.get("evaluation_scope")=="owner_photos_with_prior_exposure"
    if (ROOT/"settings/owner-only-data.json").is_file():
        if not owner or split.get("ownership_sha256")!=sha256(owner_registry):
            raise ValueError("只允许恢复通过本人数据审计的实验。")
    if owner:
        ledger=ROOT/"runs"/"holdout-ledger"/("owner-reshuffled-20261126" if shuffled else "owner-only")
        ledger.mkdir(exist_ok=True)
    if shuffled:
        expected={h for h,v in load(owner_registry)["images"].items() if v["role"]=="test"}
        if wanted!=expected or split.get("test_policy_sha256")!=sha256(owner_registry): raise ValueError("重划分的测试名单发生变化")
    elif policy_file.exists():
        policy=load(policy_file)
        if not target or wanted!={r["sha256"] for r in policy["photos"]} or split.get("test_policy_sha256")!=sha256(policy_file):
            raise ValueError("本项目已指定仅使用昨天本人拍摄的照片测试。请使用本人照片留出方案创建新实验。")
    elif target:raise ValueError("缺少本人测试照片登记清单。")
    if wanted & development or sources & dev_groups or any(rows[i]["group"]==rows[j]["group"] for i in split["test"] for j in split["train"]+split["val"]):
        raise ValueError("本次训练、验证与测试的采集来源重叠。")
    for f in (ROOT/"runs"/"development-ledger").glob("*.json"):
        if target:
            continue  # Explicitly labelled historical reuse; the current run has a separate sealed source check.
        info=load(f)
        if wanted.intersection(info["images"]) or sources.intersection(info["origins"]) or any(
            (a ^ int(b,16)).bit_count()<=6 for a in held_hashes for b in info.get("fingerprints",[])):
            raise ValueError("指定测试来源已在历史训练或验证中使用。")
    for f in ledger.glob("*.json"):
        info=load(f)
        near=any((int(a,16)^int(b,16)).bit_count()<=6 for a in info.get("fingerprints",[]) for b in {r["phash"] for r in rows})
        if near or wanted.intersection(info["images"]) or sources.intersection(info["origins"]) or development.intersection(info["images"]) or dev_groups.intersection(info["origins"]):
            if (owner and not claim and info.get("scope")==split.get("evaluation_scope") and info["run"]!=str(folder)
                    and set(info["images"])==wanted and not development.intersection(info["images"])
                    and not dev_groups.intersection(info["origins"])):
                return info["run"]
            if info["run"]!=str(folder) or claim:raise ValueError("测试来源已有评估登记，不能重新用于选参或启动第二次测试。")
    if claim:
        path=ledger/(digest(sorted(wanted))+".json")
        with path.open("x",encoding="utf8") as out:
            json.dump(dict(run=str(folder),images=sorted(wanted),origins=sorted(sources),fingerprints=sorted(rows[i]["phash"] for i in split["test"]),lock=sha256(folder/"model-lock.json"),scope=split.get("evaluation_scope","fresh")),out)

def run(data,folder,audit_only=False,fixed=None,limits=None):
    import torch
    from experiment_report import report
    os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/"settings"))
    os.environ.setdefault("MPLCONFIGDIR",str(folder/"plot-settings"))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    from ultralytics import settings
    settings.update({"sync":False,"wandb":False,"mlflow":False,"comet":False,"clearml":False})
    statefile=folder/"experiment.json";folder.mkdir(exist_ok=True,parents=True)
    state=load(statefile) if statefile.exists() else dict(status="preparing",ranking=[],validation=[],created=datetime.now().isoformat())
    def flush():
        save(statefile,state);report(folder,state)
    def progress(msg,trial=1,total=1,epoch=0,epochs=1):
        emit(EVENT,message=msg,trial=trial,total=max(1,total),epoch=epoch,epochs=epochs)
    try:
        if state.get("dataset") and state["dataset"]!=str(data):raise ValueError("恢复目录属于另一个数据集")
        state.pop("error",None)
        state["dataset"]=str(data)
        progress("检查采集来源、相似图和历史测试记录")
        if state.get("status")=="completed":
            lock=load(folder/"model-lock.json")
            if any(sha256(Path(lock[k]))!=lock[k+"_sha"] for k in ("pt","onnx")):raise ValueError("已锁定模型校验失败")
            emit(RESULT,**state["result"]);return 0
        if (folder/"protocol.json").exists():
            # Audit again without overwriting the immutable saved manifest.
            rows=load(folder/"audit.json")["rows"];split=load(folder/"split.json");summary=load(folder/"audit.json")["summary"]
            if any(sha256(Path(r["path"]))!=r["sha"] or sha256(Path(r["label"]))!=r["label_sha"] for r in rows):
                raise ValueError("输入图片或标注已变化，请建立新实验。")
        else:
            rows,split,summary=audit(data,folder)
        config=yaml.safe_load(data.read_text(encoding="utf-8-sig"));base=(data.parent/config.get("path",".")).resolve()
        from tune_chess import image_paths
        source_signature=digest(dict(yaml=sha256(data),groups=sha256(base/config["groups"]) if config.get("groups") else None,
            paths={part:[str(path) for path in image_paths(config[part],base)] for part in ("train","val","test") if config.get(part)}))
        versions={n:importlib.metadata.version(n) for n in ("torch","torchvision","ultralytics","numpy","onnx","onnxruntime","opencv-python","scipy")}
        gpu=torch.cuda.is_available()
        hardware=dict(gpu=torch.cuda.get_device_name() if gpu else "CPU",free_mib=int(torch.cuda.mem_get_info()[0]/2**20) if gpu else 0,
                      total_mib=int(torch.cuda.mem_get_info()[1]/2**20) if gpu else 0,platform=platform.platform(),python=sys.version,cuda=torch.version.cuda)
        protofile=folder/"protocol.json"
        plan=load(protofile)["plan"] if protofile.exists() else make_plan(rows,split,hardware,limits)
        if limits and protofile.exists() and load(protofile).get("limits")!=limits:raise ValueError("搜索范围与已保存的实验不同。")
        if fixed:
            epochs,batch,size=fixed
            if not (1<=epochs<=300 and 1<=batch<=32 and 320<=size<=1280 and size%32==0):
                raise ValueError("手动参数超出支持范围。")
            if protofile.exists() and load(protofile).get("fixed")!=list(fixed):raise ValueError("手动配置与已保存的实验不一致。")
            if not protofile.exists():
                c=dict(model="yolo26s",optimizer="AdamW",lr0=.001,weight_decay=.0005,batch=batch,imgsz=size,augment="light")
                plan.update(grid={k:[v] for k,v in c.items()},candidates={"M01":c},feasible_grid=1,budgets=[min(epochs,4)],
                            finalists=1,retain=1,horizon=epochs,patience=max(3,epochs//3))
        fingerprint=digest(dict(source_signature=source_signature,manifest=sha256(folder/"audit.json"),split=sha256(folder/"split.json"),
             seed=plan,versions=versions,hardware=[hardware["gpu"],hardware["cuda"],hardware["python"]],
             source={n:sha256(ROOT/n) for n in ("experiment.py","experiment_data.py","experiment_fit.py","experiment_metrics.py","train_chess.py","tune_chess.py")},
             rotation_source=[sha256(ROOT/n) for n in ("owner_rotation.py","owner_operating.py")] if split.get("evaluation_scope")=="owner_reshuffled" else None,
             initialization=(sha256(Path(__import__("ultralytics").__file__).parent/"cfg/models/26/yolo26.yaml") if plan.get("initialization")=="scratch" else None),
             weights={} if plan.get("initialization")=="scratch" else {n:sha256(ROOT/"assets"/(n+".pt")) for n in plan["grid"]["model"]}))
        if protofile.exists():
            if load(protofile)["fingerprint"]!=fingerprint:raise ValueError("协议、代码、权重或环境已变化，请建立新实验。")
        else:
            save(protofile,dict(plan=plan,hardware=hardware,versions=versions,fingerprint=fingerprint,fixed=fixed,limits=limits,source_signature=source_signature))
        prior_owner_run=ledger_check(folder,rows,split)
        if prior_owner_run: state["prior_owner_test_run"]=prior_owner_run
        state.update(counts={k:len(split[k]) for k in ("train","val","test","folds")},hardware=hardware["gpu"],
                     groups=summary["groups"],status="audited",evaluation_scope=split.get("evaluation_scope","fresh"))
        flush()
        if audit_only:
            emit(RESULT,run=str(folder),report=str(folder/"report.html"),status="audited",counts=state["counts"]);return 0
        # Materialize an immutable, relocatable snapshot retained with the run.
        snapshot=[]
        for i,row in enumerate(rows):
            if (folder/"cancel.request").exists():raise Paused()
            dst=folder/"snapshot/images"/(f"{i:06d}"+Path(row["path"]).suffix.lower())
            lab=folder/"snapshot/labels"/(f"{i:06d}.txt")
            for key,expected,out in (("path","sha",dst),("label","label_sha",lab)):
                if not out.exists():atomic_copy(Path(row[key]),out)
                if sha256(out)!=row[expected]:raise ValueError(f"快照校验失败 {out}")
            snapshot.append(dict(row,path=str(dst),label=str(lab)))
        # Record actual development exposure before the first optimization step.
        usage=ROOT/"runs"/"development-ledger"/(fingerprint+".json")
        save(usage,dict(images=sorted({rows[i]["sha"] for i in split["train"]+split["val"]}),
                        origins=sorted({rows[i]["origin"] for i in split["train"]+split["val"]}),
                        fingerprints=sorted({rows[i]["phash"] for i in split["train"]+split["val"]})))
        rows=snapshot;cfgs=plan["candidates"];active=list(cfgs);cv=[]
        total=len(active)*max(1,plan["folds"])+(len(plan["budgets"])-1)*plan["retain"]*max(1,plan["folds"])+plan["finalists"]*len(plan["seeds"])+2
        step=0
        def train_job(name,candidate,view,seed,budget,final=False,config=None):
            nonlocal step
            step+=1;cfg=config or cfgs[candidate]
            progress(name,step,total)
            receipt=folder/"fits"/name/f"budget-{budget}.json"
            if receipt.exists():return load(receipt)
            result=fit(folder/"fits"/name,cfg,view,seed,budget if final else plan["horizon"],budget,folder,
                       lambda e,b:progress(name,step,total,e,b),final=final,patience=plan["patience"],scratch=plan.get("initialization")=="scratch")
            save(receipt,result)
            return result
        state["status"]="searching"
        heldout=plan.get("selection_method")=="heldout"
        for stage,budget in enumerate(plan["budgets"],1):
            table=[]
            for cid in active:
                folds=[]
                for k,held in enumerate([split["val"]] if heldout else split["folds"]):
                    train=split["train"] if heldout else sorted(set(split["train"])-set(held))
                    datafile=data_view(folder,"selection" if heldout else f"fold-{k+1}",rows,train,held)
                    name=f"{cid}-validation-{plan['seeds'][0]}" if heldout else f"{cid}-fold-{k+1}"
                    r=train_job(name,cid,datafile,plan["seeds"][0],budget)
                    metrics=r["metrics"];p=metrics["metrics/precision(B)"];rec=metrics["metrics/recall(B)"]
                    folds.append(dict(fold=k+1,epoch=r["best_epoch"],map50_95=r["score"],map50=metrics["metrics/mAP50(B)"],
                            precision=p,recall=rec,f1=2*p*rec/max(1e-12,p+rec),batch=r["batch"]))
                m={field:stats([f[field] for f in folds]) for field in ("map50_95","map50","precision","recall","f1")}
                score=m["map50_95"]["mean"]-.15*m["map50_95"]["sd"]
                table.append(dict(id=cid,budget=budget,folds=[] if heldout else folds,validation_result=folds[0] if heldout else None,metrics=m,score=score))
                state["ranking"]=cv+sorted(table,key=lambda x:-x["score"]);flush()
            table.sort(key=lambda x:(-x["score"],-x["metrics"]["f1"]["mean"],x["id"]))
            cv+=table;active=[r["id"] for r in table[:plan["retain"] if stage==1 else plan["finalists"]]]
            if plan.get("control") and not fixed:
                active=[plan["control"],next(r["id"] for r in table if r["id"]!=plan["control"])]
        state["ranking"]=cv;state["status"]="validating";state["validation"]=[]
        datafile=data_view(folder,"selection",rows,split["train"],split["val"])
        for cid in active:
            jobs=[]
            for seed in plan["seeds"]:
                name=f"{cid}-validation-{seed}"
                res=train_job(name,cid,datafile,seed,plan["horizon"])
                jobs.append((name,seed,res))
            from owner_operating import compare_modes
            if split.get("evaluation_scope")=="owner_reshuffled":
                best_mode=compare_modes(folder,cid,cfgs[cid],jobs,rows,split["val"],predict,evaluate,stats)
                state["validation"].append(best_mode);flush();continue
            combined=[];outcomes=[]
            for name,seed,res in jobs:
                path=folder/"fits"/name/"validation-predictions.json"
                pred=load(path) if path.exists() else predict(res["checkpoint"],rows,split["val"],cfgs[cid],path)
                combined.extend(pred);outcomes.append((seed,res,pred))
            threshold=evaluate(combined,rows)["confidence"]; details=[]
            for seed,res,pred in outcomes:
                measured=evaluate(pred,rows,threshold);save(folder/"fits"/f"{cid}-validation-{seed}"/"metrics.json",measured)
                details.append(dict(seed=seed,best_epoch=res["best_epoch"],batch=res["batch"],
                                    **{k:measured[k] for k in ("map50_95","map50","precision","recall","f1","latency_p50_ms","latency_p95_ms")}))
            m={k:stats([r[k] for r in details]) for k in ("map50_95","map50","precision","recall","f1","latency_p50_ms","latency_p95_ms")}
            state["validation"].append(dict(id=cid,seeds=details,metrics=m,confidence=threshold,
                score=m["map50_95"]["mean"]-.15*m["map50_95"]["sd"],epochs=max(1,round(statistics.median(r["best_epoch"] for r in details)))))
            flush()
        win=max(state["validation"],key=lambda r:(r["score"],r["metrics"]["f1"]["mean"],-r["metrics"]["latency_p50_ms"]["mean"]))
        cid=win["id"];cfg=dict(cfgs[cid],batch=min(r["batch"] for r in win["seeds"]))
        if "agnostic_nms" in win: cfg["agnostic_nms"]=win["agnostic_nms"]
        selection=dict(candidate=cid,config=cfg,confidence=win["confidence"],epochs=win["epochs"],seed=plan["refit_seed"])
        save(folder/"selection.json",selection);state.update(status="refitting",selected=selection);flush()
        union=split["train"]+split["val"];datafile=data_view(folder,"refit",rows,union,union[:1])
        best=train_job("final",cid,datafile,plan["refit_seed"],win["epochs"],True,cfg)
        if best["epoch"]!=win["epochs"] or best["batch"]!=cfg["batch"]:raise ValueError("最终训练偏离锁定的轮数或批大小")
        final=folder/"model";final.mkdir(exist_ok=True);pt=final/"chess.pt"
        lockfile=folder/"model-lock.json"
        if lockfile.exists():
            lock=load(lockfile);onnx=Path(lock["onnx"])
            if lock["pt_sha"]!=sha256(pt) or lock["onnx_sha"]!=sha256(onnx) or lock["selection"]!=selection:raise ValueError("模型锁校验失败")
        else:
            from ultralytics.utils.torch_utils import strip_optimizer
            strip_optimizer(best["checkpoint"],s=str(pt))
            progress("用开发集样本比对 PyTorch 和 ONNX",total-1,total)
            chosen=random.Random(37).sample(union,min(12,len(union)))
            onnx=export_check(pt,rows,chosen,cfg["imgsz"],win["confidence"],final,cfg.get("agnostic_nms",False))
            lock=dict(pt=str(pt),onnx=str(onnx),pt_sha=sha256(pt),onnx_sha=sha256(onnx),selection=selection,fingerprint=fingerprint)
            save(lockfile,lock)
        if (folder/"cancel.request").exists():raise Paused()
        if prior_owner_run:
            progress("手机照片已完成一次测试。本次仅报告验证结果。",total,total)
        else:
            state["status"]="testing";flush();progress("评估已锁定模型 · 本人照片留出测试" if split.get("evaluation_scope") else "评估已锁定模型 · 独立测试",total,total)
            predfile=folder/"test-predictions.json"
            if not predfile.exists():
                ledger_check(folder,rows,split,claim=True)
                pred=predict(pt,rows,split["test"],cfg,predfile)
            else:pred=load(predfile)
            test=evaluate(pred,rows,win["confidence"]);save(folder/"test-metrics.json",test)
        state.update(status="completed",result=dict(run=str(folder),report=str(folder/"report.html"),
              checkpoint=str(pt),onnx=str(onnx),recommended=cid,status="completed",counts=state["counts"],test_status="previously_used" if prior_owner_run else "evaluated"))
        flush();emit(RESULT,**state["result"]);return 0
    except (KeyboardInterrupt,Paused):
        state.update(status="paused",error="已保存已完成的折和轮次，可恢复实验。");code=130
    except Exception as error:
        import traceback
        traceback.print_exc();state.update(status="failed",error=str(error));code=1
    flush();emit(RESULT,run=str(folder),report=str(folder/"report.html"),status=state["status"],error=state.get("error"));return code

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True);parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--fixed",type=int,nargs=3,metavar=("EPOCHS","BATCH","IMGSZ"))
    args=parser.parse_args()
    with exclusive_training():
        (args.run_dir/"cancel.request").unlink(missing_ok=True)
        raise SystemExit(run(args.data.resolve(),args.run_dir.resolve(),args.audit_only,args.fixed))


