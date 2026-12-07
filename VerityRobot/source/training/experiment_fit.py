"""Persistent multi-fidelity fits. Every promotion continues on the original LR schedule."""
import csv
import gc
import os
from pathlib import Path
import shutil
import time
from experiment_data import load, save
from train_chess import ROOT

class RungComplete(Exception): pass
class Paused(Exception): pass

def atomic_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    pending=dst.with_suffix(".copying")
    shutil.copyfile(src,pending)
    pending.replace(dst)

def fit(folder, cfg, data, seed, horizon, budget, run, progress, *, final=False, patience=5, scratch=False):
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer
    folder.mkdir(parents=True,exist_ok=True)
    state_path=folder/"fit.json"
    state=load(state_path) if state_path.exists() else dict(epoch=0,best_epoch=0,score=-1,seconds=0,peak_mib=0,attempts=[])
    if state["epoch"]>=budget or state.get("finished"): return state
    class Trainer(DetectionTrainer):
        def build_dataset(self,img_path,mode="train",batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=="train" and cfg["augment"] in {"quarter-turn","quarter-turn+exposure"}:
                from owner_rotation import QuarterTurn
                dataset.transforms.insert(0,QuarterTurn())
            return dataset
        def validate(self):
            if final: return {},0.0
            return super().validate()
        def final_eval(self):
            pass  # The controller evaluates the selected checkpoint outside the training loop.
    device=0 if torch.cuda.is_available() else "cpu"
    batch=state.get("batch",cfg["batch"])
    while True:
        if (run/"cancel.request").exists(): raise Paused()
        attempt=folder/f"batch-{batch}"
        attempt.mkdir(exist_ok=True)
        resume=Path(state["resume_checkpoint"]) if state.get("resume_checkpoint") else attempt/"resume.pt"
        if scratch:
            from ultralytics.utils.torch_utils import init_seeds
            init_seeds(seed,deterministic=True)
        initial=cfg["model"]+".yaml" if scratch else ROOT/"assets"/(cfg["model"]+".pt")
        model=YOLO(str(resume if resume.exists() else initial))
        if device==0:torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        def checkpoint(trainer):
            nonlocal start
            epoch=trainer.epoch+1
            score=0 if final else float(trainer.metrics["metrics/mAP50-95(B)"])
            if not final and not 0<=score<=1:raise ValueError("验证 mAP 无效")
            # Keep a complete checkpoint for resume even if a later framework write is interrupted.
            generation=attempt/f"checkpoint-{epoch:04d}.pt"
            os.replace(trainer.last,generation)
            previous=[state.get("resume_checkpoint"),state.get("checkpoint")]
            state["resume_checkpoint"]=str(generation)
            if final or score>state["score"]:
                state.update(score=score,best_epoch=epoch,checkpoint=str(generation),
                             metrics={k:float(v) for k,v in trainer.metrics.items()})
            now=time.perf_counter()
            state.update(epoch=epoch,batch=int(trainer.batch_size),amp=bool(trainer.amp),
                         seconds=state["seconds"]+now-start,
                         peak_mib=max(state["peak_mib"],round(torch.cuda.max_memory_reserved()/2**20,1) if device==0 else 0),
                         csv=str(trainer.csv))
            start=now
            state["finished"]=epoch>=horizon or (not final and epoch-state["best_epoch"]>=patience)
            save(state_path,state)
            # Reclaim superseded generation files only after both committed references are durable.
            for name in set(previous)-{None,state["checkpoint"],state["resume_checkpoint"]}:
                old=Path(name)
                if old.parent==attempt and old.name.startswith("checkpoint-") and not old.is_symlink():
                    old.unlink(missing_ok=True)
            progress(epoch,budget)
            if (run/"cancel.request").exists(): raise Paused()
            if state["finished"] or epoch>=budget:raise RungComplete()
        def check_batch(trainer):
            if int(trainer.batch_size)!=batch:
                raise RuntimeError("CUDA out of memory: batch size changed inside trainer")
        model.add_callback("on_train_epoch_start",check_batch)
        model.add_callback("on_model_save",checkpoint)
        # A restarted process can find a durable resume checkpoint even if fit.json was not yet committed.
        if resume.exists():
            ck=torch.load(resume,map_location="cpu",weights_only=False)
            saved_epoch=ck["epoch"]+1;del ck
            if saved_epoch!=state["epoch"]:
                raise RuntimeError("断点与轮次记录不一致，请检查该试验的检查点。")
        try:
            model.train(trainer=Trainer,data=str(data),project=str(attempt),name="fit",exist_ok=True,
                        resume=str(resume) if resume.exists() else False,epochs=horizon,
                        pretrained=not scratch,patience=0,amp=device==0,device=device,seed=seed,deterministic=True,
                        workers=0,nms=False,batch=batch,imgsz=cfg["imgsz"],optimizer=cfg["optimizer"],
                        lr0=cfg["lr0"],weight_decay=cfg["weight_decay"],warmup_epochs=min(2,horizon/8),
                        fliplr=0,flipud=0,mosaic=.30 if cfg["augment"]=="lighting+scale" else 0,
                        hsv_s=.30 if cfg["augment"]=="lighting+scale" else .12,
                        hsv_v=.35 if cfg["augment"] in {"lighting+scale","quarter-turn+exposure"} else .12,
                        scale=.22 if cfg["augment"] in {"lighting+scale","quarter-turn+exposure"} else .10,
                        close_mosaic=0,cache=False,plots=False,verbose=False,val=not final)
        except RungComplete:
            return state
        except (torch.OutOfMemoryError,RuntimeError) as exc:
            if final or "out of memory" not in str(exc).lower() or batch<=1: raise
            state["attempts"].append(dict(batch=batch,reason=str(exc),epoch=state["epoch"]))
            batch=max(1,batch//2)
            state.update(epoch=0,best_epoch=0,score=-1,batch=batch,finished=False)
            state.pop("resume_checkpoint",None)
            state.pop("checkpoint",None)
            save(state_path,state)
        finally:
            del model
            gc.collect()
            if device==0:torch.cuda.empty_cache()
        if state.get("finished"):return state

