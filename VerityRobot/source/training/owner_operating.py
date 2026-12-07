"""Compare native YOLO26 decoding options on validation predictions only."""
from pathlib import Path
from statistics import median
from experiment_data import load,save

def compare_modes(folder,cid,cfg,jobs,rows,ids,predict,evaluate,stats):
    options=[]
    for agnostic in (False,True):
        outcomes=[];all_predictions=[]
        for name,seed,res in jobs:
            path=folder/"fits"/name/("validation-single-class.json" if agnostic else "validation-predictions.json")
            p=load(path) if path.exists() else predict(res["checkpoint"],rows,ids,dict(cfg,agnostic_nms=agnostic),path)
            outcomes.append((name,seed,res,p));all_predictions.extend(p)
        confidence=evaluate(all_predictions,rows)["confidence"];details=[]
        for name,seed,res,p in outcomes:
            m=evaluate(p,rows,confidence)
            save(folder/"fits"/name/("metrics-single-class.json" if agnostic else "metrics.json"),m)
            details.append(dict(seed=seed,best_epoch=res["best_epoch"],batch=res["batch"],**{k:m[k] for k in ("map50_95","map50","precision","recall","f1","latency_p50_ms","latency_p95_ms")}))
        metrics={k:stats([s[k] for s in details]) for k in ("map50_95","map50","precision","recall","f1","latency_p50_ms","latency_p95_ms")}
        utility=stats([.6*s["map50_95"]+.4*s["f1"] for s in details])
        options.append(dict(id=cid,seeds=details,metrics=metrics,confidence=confidence,agnostic_nms=agnostic,
             score=utility["mean"]-.15*utility["sd"],epochs=max(1,round(median(s["best_epoch"] for s in details)))))
    save(folder/"fits"/cid/"decoding.json",options)
    return max(options,key=lambda o:(o["score"],o["metrics"]["f1"]["mean"]))

