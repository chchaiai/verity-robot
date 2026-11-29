"""Compute detection metrics from one saved prediction pass, including the locked operating point."""
import math
from pathlib import Path
import statistics
import time
import cv2
import numpy as np
from train_chess import CLASS_NAMES
from tune_chess import read_labels
from experiment_data import load,save

def overlap(a,b):
    lt=np.maximum(a[:,None,:2],b[None,:,:2]);rb=np.minimum(a[:,None,2:4],b[None,:,2:4])
    inter=np.maximum(0,rb-lt).prod(2)
    area=lambda x:np.maximum(0,x[:,2:4]-x[:,:2]).prod(1)
    return inter/np.maximum(1e-10,area(a)[:,None]+area(b)[None,:]-inter)

def truth(row):
    ans=[]
    for cls,x,y,w,h in read_labels(Path(row["label"])):
        ans.append([(x-w/2)*row["width"],(y-h/2)*row["height"],(x+w/2)*row["width"],(y+h/2)*row["height"],cls])
    return np.asarray(ans).reshape(-1,5)

def predict(pt, rows, ids, cfg, path):
    import torch
    from ultralytics import YOLO
    model=YOLO(str(pt));device=0 if torch.cuda.is_available() else "cpu"
    def forward(im):
        return model.predict(im,device=device,imgsz=cfg["imgsz"],conf=.001,max_det=300,agnostic_nms=cfg.get("agnostic_nms",False),nms=False,rect=False,verbose=False)[0].boxes.data.cpu().numpy()
    # Warm-up on a neutral frame; every test image is passed to the model once.
    blank=np.full((cfg["imgsz"],cfg["imgsz"],3),114,np.uint8)
    for _ in range(3):forward(blank)
    out=[]
    for i in ids:
        row=rows[i];im=cv2.imdecode(np.fromfile(row["path"],np.uint8),cv2.IMREAD_COLOR)
        if im is None:raise ValueError(row["path"])
        start=time.perf_counter();det=forward(im);ms=(time.perf_counter()-start)*1000
        if not np.isfinite(det).all():raise RuntimeError("预测包含非有限数值")
        out.append(dict(i=i,boxes=det.tolist(),ms=ms))
    save(path,out)
    return out

def greedy(pred,gt,iou,limit,classes=True):
    used=set();pairs=[]
    for j,p in enumerate(pred):
        allowed=[i for i in np.flatnonzero(iou[j]>=limit) if i not in used and (not classes or p[5]==gt[i,4])]
        if allowed:
            ix=max(allowed,key=lambda i:iou[j,i]);used.add(ix);pairs.append((j,ix))
    return pairs

def evaluate(predictions,rows,threshold=None):
    n=len(CLASS_NAMES);levels=np.linspace(.50,.95,10)
    all_det=[];targets=np.zeros(n,int);images=[]
    for record in predictions:
        gt=truth(rows[record["i"]])
        det=np.asarray(record["boxes"],dtype=float).reshape(-1,6)
        det=det[np.argsort(-det[:,4],kind="stable")]
        iou=overlap(det,gt)
        tp=np.zeros((len(det),10),bool)
        for k,at in enumerate(levels):
            for j,_ in greedy(det,gt,iou,at):tp[j,k]=True
        for j,p in enumerate(det):all_det.append((p[4],int(p[5]),tp[j]))
        targets+=np.bincount(gt[:,4].astype(int),minlength=n)
        images.append((record["i"],det,gt,iou))
    all_det.sort(key=lambda x:-x[0])
    scores=np.array([x[0] for x in all_det]);cls=np.array([x[1] for x in all_det],int)
    true=np.array([x[2] for x in all_det],bool).reshape(-1,10)
    def pr(th):
        sel=scores>=th
        tp=np.bincount(cls[sel],weights=true[sel,0],minlength=n)
        seen=np.bincount(cls[sel],minlength=n)
        return tp,np.divide(tp,np.maximum(seen,1)),tp/np.maximum(targets,1),seen
    def micro(th):
        tp,_,_,seen=pr(th);p=float(tp.sum()/max(1,seen.sum()));r=float(tp.sum()/max(1,targets.sum()))
        return p,r,2*p*r/max(1e-12,p+r)
    if threshold is None:
        threshold=max(np.linspace(.01,.95,95),key=lambda th:(micro(th)[2],th))
    tp,p,r,seen=pr(threshold);records=[];curve={};aps=[]
    for c,name in enumerate(CLASS_NAMES):
        sel=cls==c;hits=np.cumsum(true[sel],axis=0)
        ap=None
        if targets[c]:
            rec=hits/targets[c];prec=hits/np.arange(1,1+len(hits))[:,None]
            env=np.maximum.accumulate(prec[::-1],axis=0)[::-1]
            ap=[];grid=np.linspace(0,1,101)
            for k in range(10):
                envelope=np.r_[env[:,k],0][np.searchsorted(rec[:,k],grid,"left")]
                ap.append(float(envelope.mean()))
                if k==0:curve[name]=envelope.tolist()
            aps.append(ap)
        records.append(dict(name=name,targets=int(targets[c]),predicted=int(seen[c]),tp=int(tp[c]),
             precision=float(p[c]) if seen[c] or targets[c] else None,recall=float(r[c]) if targets[c] else None,
             ap50=ap[0] if ap else None,map50_95=float(np.mean(ap)) if ap else None))
    if not aps:raise ValueError("评估集没有可评价的标注框。")
    matrix=np.zeros((n+1,n+1),int);fail=[];correct=0
    for i,det,gt,iou in images:
        keep=det[:,4]>=threshold;det=det[keep]
        pairs=greedy(det,gt,iou[keep],.5,False)
        pi={a for a,b in pairs};gi={b for a,b in pairs};wrong=0
        for a,b in pairs:
            matrix[int(gt[b,4]),int(det[a,5])]+=1
            wrong+=int(gt[b,4]!=det[a,5])
        for j,c in enumerate(det[:,5]):
            if j not in pi:matrix[n,int(c)]+=1
        for j,c in enumerate(gt[:,4]):
            if j not in gi:matrix[int(c),n]+=1
        fp=len(det)-len(pi);fn=len(gt)-len(gi)
        if fp+fn+wrong:fail.append(dict(image=rows[i]["path"],false_positive=fp,miss=fn,wrong_class=wrong))
        else: correct+=1
    pp,rr,f1=micro(threshold);ms=[row["ms"] for row in predictions]
    return dict(map50_95=float(np.mean(aps)),map50=float(np.mean(np.asarray(aps)[:,0])),precision=pp,recall=rr,
                f1=f1,confidence=float(threshold),images=len(images),exact_images=correct,classes=records,
                pr_curve=curve,confusion=matrix.tolist(),failures=fail,
                latency_p50_ms=float(np.median(ms)),latency_p95_ms=float(np.percentile(ms,95)))

def export_check(pt,rows,ids,size,threshold,folder,agnostic=False):
    import onnx
    import torch
    from scipy.optimize import linear_sum_assignment
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from train_chess import ROOT,verify_export
    import sys
    sys.path.insert(0,str(ROOT/"integration"))
    from yolo26_detector import Yolo26Detector
    onnx_path=Path(YOLO(str(pt)).export(format="onnx",imgsz=size,opset=12,simplify=False,nms=False,agnostic_nms=agnostic,device="cpu"))
    graph=onnx.load(str(onnx_path))
    if graph.ir_version>8:raise ValueError("导出图 IR 超出原版运行时范围")
    onnx.helper.set_model_props(graph,{**{m.key:m.value for m in graph.metadata_props},"veritybot_confidence":str(threshold)})
    onnx.save(graph,str(onnx_path));verify_export(onnx_path,size)
    detector=Yolo26Detector(onnx_path);net=YOLO(str(pt)).model.cpu().float().eval()
    net.end2end=True
    net.set_head_attr(agnostic_nms=agnostic)
    net=net.fuse(verbose=False)
    transform=LetterBox((size,size),auto=False)
    checks=[];elapsed=[]
    for i in ids:
        im=cv2.imdecode(np.fromfile(rows[i]["path"],np.uint8),cv2.IMREAD_COLOR)
        tensor=np.ascontiguousarray(transform(image=im)[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
        with torch.inference_mode():
            out=net(torch.from_numpy(tensor))
        arr=(out[0] if isinstance(out,(tuple,list)) else out)[0].cpu().numpy()
        other=detector.infer(tensor)
        if arr.shape!=other.shape or not np.isfinite(other).all():raise ValueError("导出张量无效")
        # Compare all operational detections and the strongest response on sparse images.
        checks_for_image=[]
        for cut in [threshold,max(.000001,min(arr[:,4].max(),other[:,4].max())*.9)]:
            a=arr[arr[:,4]>=cut];b=other[other[:,4]>=cut]
            if len(a)!=len(b):raise ValueError("ONNX 与 PyTorch 检测数量不同")
            mx=conf=0
            if len(a):
                ai,bi=linear_sum_assignment(1-overlap(a,b)+10*(a[:,5,None]!=b[None,:,5]))
                mx=float(np.max(np.abs(a[ai,:4]-b[bi,:4])));conf=float(np.max(np.abs(a[ai,4]-b[bi,4])))
                if not np.array_equal(a[ai,5],b[bi,5]) or mx>.25 or conf>.001:
                    raise ValueError(f"ONNX 数值比对失败，边框差 {mx}，分数差 {conf}")
            checks_for_image.append(dict(count=len(a),box_max_px=mx,score_max=conf))
        if not elapsed:
            for _ in range(3):detector.detect(im,threshold)
        start=time.perf_counter();detector.detect(im,threshold);elapsed.append((time.perf_counter()-start)*1000)
        checks.append(dict(image=rows[i]["path"],checks=checks_for_image))
    save(folder/"parity.json",dict(checks=checks,confidence=threshold,device="CPUExecutionProvider, <=4 threads",
                                  p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95))))
    return onnx_path

