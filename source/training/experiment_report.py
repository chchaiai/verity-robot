"""Write a local HTML report from measurements on disk. Empty stages stay empty."""
import csv
from html import escape
from pathlib import Path
import statistics
from experiment_data import load

def table(headers,rows):
    return "<table><thead><tr>"+"".join("<th>"+escape(str(h))+"</th>" for h in headers)+"</tr></thead><tbody>"+"".join(
        "<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>"
def fmt(n):return "—" if n is None else f"{n:.4f}"
def spread(obj):return fmt(obj["mean"])+" ± "+fmt(obj["sd"])
def figures(folder,metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from train_chess import CLASS_NAMES
    fig,ax=plt.subplots(figsize=(9,5))
    for name,curve in metrics["pr_curve"].items():ax.plot(np.linspace(0,1,101),curve,label=name)
    ax.set(xlabel="Recall",ylabel="Precision",title="Test set  |  IoU 0.50",xlim=(0,1),ylim=(0,1.02))
    ax.legend(ncols=2,fontsize=8,loc="center left",bbox_to_anchor=(1,0.5));fig.tight_layout();fig.savefig(folder/"pr.png");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,7))
    im=ax.imshow(np.log1p(metrics["confusion"]),cmap="Blues");names=list(CLASS_NAMES)+["background"]
    ax.set(xticks=range(len(names)),xticklabels=names,yticks=range(len(names)),yticklabels=names,xlabel="Predicted",ylabel="Ground truth")
    for y,row in enumerate(metrics["confusion"]):
        for x,num in enumerate(row):
            if num:ax.text(x,y,str(num),ha="center",va="center",fontsize=7,color="white" if np.log1p(num)>im.get_clim()[1]*.55 else "black")
    ax.tick_params(axis="x",rotation=65);fig.tight_layout();fig.savefig(folder/"confusion.png");plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.5))
    for p in sorted((folder/"fits").glob("*/fit.json")):
        s=load(p);path=Path(s["csv"])
        if not path.exists():continue
        with path.open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
        epochs=[int(r["epoch"]) for r in rows]
        if p.parent.name!="final":
            ax.plot(epochs,[float(r["metrics/mAP50-95(B)"]) for r in rows],alpha=.7,label=p.parent.name)
        if p.parent.name=="final":
            for field in rows[0]:
                if field.startswith("train/"):bx.plot(epochs,[float(r[field]) for r in rows],label=field)
    ax.set(xlabel="Epoch",ylabel="Validation mAP50-95");bx.set(xlabel="Refit epoch",ylabel="Training loss")
    ax.legend(fontsize=6,ncols=2);bx.legend(fontsize=8);fig.tight_layout();fig.savefig(folder/"training.png");plt.close(fig)

def examples(folder,metrics):
    """Draw ground truth and locked predictions side by side without running the model again."""
    from PIL import Image,ImageDraw
    from tune_chess import read_labels
    from train_chess import CLASS_NAMES
    from html import escape
    predictions={p["i"]:p for p in load(folder/"test-predictions.json")}
    failures=sorted(metrics["failures"],key=lambda r:-(r["false_positive"]+r["miss"]+r["wrong_class"]))[:6]
    if not failures:return ""
    dst=folder/"failure-cases";dst.mkdir(exist_ok=True);html=[]
    for r in failures:
        path=Path(r["image"]);i=int(path.stem)
        original=Image.open(path).convert("RGB")
        original.thumbnail((600,450))
        w,h=original.size
        gt=read_labels(path.parent.parent.parent/"labels"/(path.stem+".txt")) if path.parent.name!="images" else read_labels(path.parent.parent/"labels"/(path.stem+".txt"))
        # Snapshot paths are stable numeric image ids.
        audited=load(folder/"audit.json")["rows"][i]
        sx,sy=w/audited["width"],h/audited["height"]
        panel=Image.new("RGB",(2*w,h+26),"#1c272d")
        panel.paste(original,(0,26));panel.paste(original,(w,26));draw=ImageDraw.Draw(panel)
        draw.text((5,5),"Ground truth",fill="white");draw.text((w+5,5),f"Predictions @ {metrics['confidence']:.2f}",fill="white")
        for c,x,y,bw,bh in gt:
            x1,y1=(x-bw/2)*w,(y-bh/2)*h+26
            draw.rectangle((x1,y1,(x+bw/2)*w,(y+bh/2)*h+26),outline="#35ea81",width=2)
            draw.text((x1,max(26,y1-11)),CLASS_NAMES[c],fill="white",stroke_width=1,stroke_fill="black")
        for x1,y1,x2,y2,conf,c in predictions[i]["boxes"]:
            if conf<metrics["confidence"]:continue
            x,y=w+x1*sx,26+y1*sy
            draw.rectangle((x,y,w+x2*sx,26+y2*sy),outline="#ffb138",width=2)
            draw.text((x,max(26,y-11)),CLASS_NAMES[int(c)],fill="white",stroke_width=1,stroke_fill="black")
        file=dst/(path.stem+".jpg");panel.save(file,quality=86)
        html.append(f'<figure><img loading="lazy" src="failure-cases/{file.name}" alt="真实框与预测框"><figcaption>{escape(Path(audited["path"]).name)} · 多检 {r["false_positive"]}，漏检 {r["miss"]}，错类 {r["wrong_class"]}</figcaption></figure>')
    return "".join(html)

def report(folder,state):
    if state.get("dataset") and (folder/"protocol.json").exists() and not (folder/"reproducibility.json").exists():
        from experiment_repro import archive
        archive(folder,Path(state["dataset"]))
    stages={"preparing":"数据检查","audited":"数据检查完成","searching":"交叉验证与逐轮淘汰","validating":"独立验证与多种子比较",
            "refitting":"合并数据重训","testing":"一次独立测试","completed":"实验完成","paused":"已暂停","failed":"需要处理"}
    owner=state.get("evaluation_scope")=="owner_only"
    if owner: stages["searching"]="按验证集指标逐轮筛选"
    if owner or state.get("evaluation_scope")=="owner_photos_with_prior_exposure":stages["testing"]="本人照片留出测试"
    body=["<h1>棋子识别实验</h1><p>"+escape(stages.get(state["status"],state["status"]))+" · "+escape(state["created"])+"</p>"]
    target=state.get("evaluation_scope")=="owner_photos_with_prior_exposure"
    if state.get("evaluation_scope")=="owner_reshuffled":
        target=True
        body.append("<p>全部照片来自 G 盘 chess_trainset。按连拍、录像和近重复分组后重新划分。模型从随机初始化开始，历史实验用过这批素材。查阅 protocol.json、各候选 decoding.json 以及 selection.json 可核对验证集的选参及阈值。</p>")
    elif owner:
        target=True
        if state.get("prior_owner_test_run"):
            body.append("<p>本次只用本人录像进行训练与验证。指定手机照片已用于上一次锁定模型的测试。本次报告仅提供验证成绩。</p>")
        else: body.append("<p>训练与验证均使用本人的棋盘录像，从随机初始化开始。最终测试使用本人 11 月 25 日拍摄的 68 张去重照片。这些照片在早期实验中已经使用过。本轮在锁定模型后只测试一次。</p>")
    elif target:
        body.append("<p><strong>本人照片留出测试（历史已用）</strong>。2026 年 11 月 25 日的 73 个手机照片文件按内容去重为 68 张。它们参加过以往模型训练或验证，本轮从通用权重重新开始，全程使用外部数据进行训练、选参和定阈值。最终指标衡量新模型在这批本人照片上的表现。</p>")
    if state.get("error"):body.append("<p>"+escape(state["error"])+"</p>")
    def section(title,content):body.append("<section><h2>"+title+"</h2>"+content+"</section>")
    ap=folder/"audit.json";sp=folder/"split.json"
    if ap.exists():
        a=load(ap);s=a["summary"];rows=a["rows"]
        text=f"<p>输入 {s['images']} 张，可用 {s['usable']} 张，共 {s['groups']} 个来源组。精确重复 {s['quality']['exact_duplicates']} 张，空标注 {s['quality']['empty']} 张，低清晰度提示 {s['quality']['low_sharpness_lt_25']} 张。</p>"
        if sp.exists():
            split=load(sp);sets=["train","val","test"]
            text+=table(["划分","图片","组数","来源"],[(k,len(split[k]),len(split["group_sets"][k]),", ".join(sorted({rows[i]["source"] for i in split[k]}))) for k in sets])
            text+=table(["类别","训练框","验证框","测试框"],[[name]+[sum(rows[i]["counts"][j] for i in split[k]) for k in sets] for j,name in enumerate(s["class_names"])])
        section("样本与划分",text+'<p><a href="audit.json">逐图质量、来源和合并记录</a> · <a href="split.json">折与留出清单</a></p>')
    if (folder/"protocol.json").exists():
        proto=load(folder/"protocol.json");plan=proto["plan"]
        if plan.get("selection_method")=="heldout": body.append("<p>仅有一个独立训练采集组。网格筛选使用预留验证录像，跨种子统计衡量初始化差异。训练集内 K 折无可用估计。</p>")
        section("资源与搜索预算",f"<p>{escape(proto['hardware']['gpu'])} · 起始空闲显存 {proto['hardware']['free_mib']} MiB。可行网格 {plan['feasible_grid']} 组，选取 {len(plan['candidates'])} 组。每组 {plan['folds']} 折，阶段预算 {plan['budgets']} 轮。验证种子 {plan['seeds']}。</p>"
          +table(["候选","模型","优化器","学习率","批大小","尺寸","权重衰减","增强"],[[cid]+[c[k] for k in ("model","optimizer","lr0","batch","imgsz","weight_decay","augment")] for cid,c in plan["candidates"].items()])
          +'<p><a href="protocol.json">完整协议、版本与指纹</a></p>')
    if state["ranking"]:
        ranking=state["ranking"]
        if plan.get("selection_method")=="heldout":
            section("验证集逐轮筛选",table(["阶段轮数","候选","mAP50–95","mAP50","Precision","Recall","F1"],[[r["budget"],r["id"]]+[fmt(r["validation_result"][k]) for k in ("map50_95","map50","precision","recall","f1")] for r in ranking]))
        else: section("交叉验证排名",table(["阶段轮数","候选","mAP50–95","mAP50","Precision","Recall","F1","每折 mAP50–95"],[
            [r["budget"],r["id"]]+[spread(r["metrics"][k]) for k in ("map50_95","map50","precision","recall","f1")]+[", ".join(fmt(f["map50_95"]) for f in r["folds"])] for r in ranking]))
    if state["validation"]:
        section("独立验证",table(["候选","种子","最佳轮次","mAP50–95","F1","阈值","P50 延迟 ms"],[
            [r["id"],s["seed"],s["best_epoch"],fmt(s["map50_95"]),fmt(s["f1"]),fmt(r["confidence"]),fmt(s["latency_p50_ms"])] for r in state["validation"] for s in r["seeds"]])
            +table(["候选","跨种子 mAP50–95","跨种子 F1"],[[r["id"],spread(r["metrics"]["map50_95"]),spread(r["metrics"]["f1"])] for r in state["validation"]]))
    fits=[(p.parent.name,load(p)) for p in sorted((folder/"fits").glob("*/fit.json"))]
    if fits:section("训练资源",table(["任务","训练轮次","有效批大小","AMP","耗时 s","峰值显存 MiB"],[[n,s["epoch"],s["batch"],s.get("amp"),round(s["seconds"],1),s["peak_mib"]] for n,s in fits]))
    if (folder/"test-metrics.json").exists():
        m=load(folder/"test-metrics.json");figures(folder,m)
        sel=state["selected"]
        section("测量范围","<p>同一采集组的图片彼此相关。测试结果按图片与检测框统计，适用范围受测试来源、拍摄角度和类别覆盖限制。没有真实框的类别显示为 —。</p>")
        section("本人照片留出测试" if target else "最终独立测试",f"<p>{sel['candidate']} · 合并重训 {sel['epochs']} 轮 · 固定置信度 {m['confidence']:.2f} · {m['images']} 张 · 全图所有框匹配 {m['exact_images']} 张。</p>"
          +table(["mAP50–95","mAP50","Precision","Recall","F1","推理 P50 ms","推理 P95 ms"],[[fmt(m[k]) for k in ("map50_95","map50","precision","recall","f1","latency_p50_ms","latency_p95_ms")]])
          +"<p>AP 统计有标注的类别。Precision、Recall、F1 使用锁定阈值，IoU 为 0.50。延迟含单图预处理、模型执行、后处理与结果传回，不含文件解码。</p>"
          +table(["类别","真实框","预测框","命中","Precision","Recall","AP50","mAP50–95"],[[r["name"],r["targets"],r["predicted"],r["tp"]]+[fmt(r[k]) for k in ("precision","recall","ap50","map50_95")] for r in m["classes"]]))
        parity=load(folder/"model/parity.json")
        section("导出后的推理效率",f"<p>应用检测入口使用 ONNX Runtime CPU，在 {len(parity['checks'])} 张开发图片上预热后测得 P50 {parity['p50_ms']:.1f} ms、P95 {parity['p95_ms']:.1f} ms。计时包括缩放、模型执行和框坐标还原。</p>")
        section("训练曲线、PR 曲线与混淆矩阵",''.join(f'<img src="{n}.png" alt="{n}">' for n in ("training","pr","confusion")))
        section("失败样本",examples(folder,m)+table(["快照图片","多检","漏检","错类"],[[Path(r["image"]).name,r["false_positive"],r["miss"],r["wrong_class"]] for r in m["failures"]])+'<p><a href="test-predictions.json">逐图预测框</a> · <a href="test-metrics.json">完整测量</a></p>')
        section("模型与导出校验",'<p><a href="model/chess.pt">PyTorch</a> · <a href="model/chess.onnx">ONNX</a> · <a href="model/parity.json">数值比对及 CPU 延迟</a> · <a href="model-lock.json">锁定记录</a></p>')
    css="body{max-width:1120px;margin:40px auto;padding:0 24px;color:#202e39;background:#f8fafb;font:15px/1.65 'Microsoft YaHei',sans-serif}h1{font-size:32px}h2{font-size:20px}section{margin:28px 0;overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}th,td{padding:6px 10px;border-bottom:1px solid #dce3e7;text-align:left}th{background:#e8eff1}a{color:#006c72}img{max-width:100%;display:block;margin:14px 0}"
    path=folder/"report.pending"
    path.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>棋子识别实验</title><style>'+css+"</style>"+"".join(body)+"</html>",encoding="utf8")

    path.replace(folder/"report.html")

