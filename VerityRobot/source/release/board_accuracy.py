"""Prepare a measurement sheet or summarize independently measured TCP contacts (mm)."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

DIRECTIONS = ("A_to_I", "I_to_A", "0_to_9", "9_to_0")
KEY = ["phase", "square", "approach", "repeat"]
FIELDS = KEY + ["mapping_sha256", "nominal_x", "nominal_y", "contact_z",
                "grid_x", "grid_y", "tcp_x", "tcp_y", "evidence"]

def write_rows(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def prepare(mapping, output):
    raw = mapping.read_bytes()
    board = json.loads(raw.decode("utf-8-sig"))
    points = board["points"]
    if len(points) != 90:
        raise ValueError("Registration must contain 90 points")
    rows = []
    for phase in ("before", "after"):
        for i, (x,y) in enumerate(points):
            for direction in DIRECTIONS:
                for repeat in range(1,4):
                    rows.append(dict(phase=phase, square=chr(65+i%9)+str(i//9),
                                     approach=direction, repeat=repeat,
                                     mapping_sha256=hashlib.sha256(raw).hexdigest(),
                                     nominal_x=x, nominal_y=y, contact_z=board["heights"][0]))
    write_rows(output, FIELDS, rows)

def summarize(sheet, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    groups = defaultdict(list)
    data = []
    keys = set()
    versions = defaultdict(set)
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if not any(row[k].strip() for k in ("grid_x","grid_y","tcp_x","tcp_y","evidence")):
                continue
            key = tuple(row[k] for k in KEY)
            phase, square, direction, repeat = key
            if (key in keys or phase not in ("before","after") or len(square)!=2
                    or square[0] not in "ABCDEFGHI" or square[1] not in "0123456789"
                    or direction not in DIRECTIONS or repeat not in ("1","2","3")
                    or not row["evidence"].strip() or not row["mapping_sha256"].strip()):
                raise ValueError(f"Invalid measurement {key}")
            keys.add(key)
            versions[phase].add(row["mapping_sha256"])
            gx,gy,tx,ty = (float(row[k]) for k in ("grid_x","grid_y","tcp_x","tcp_y"))
            if not all(map(math.isfinite,(gx,gy,tx,ty))):
                raise ValueError(f"Invalid coordinates {key}")
            dx,dy = tx-gx,ty-gy
            data.append({**row,"dx":dx,"dy":dy,"distance":math.hypot(dx,dy)})
            groups[phase,square,direction].append((dx,dy,math.hypot(dx,dy)))
    if not data:
        raise ValueError("没有独立测得的吸盘落点，不能生成误差图。")
    if any(len(v)>1 for v in versions.values()):
        raise ValueError("同一阶段包含多个定位版本，请分开分析。")
    output.mkdir(parents=True,exist_ok=False)
    write_rows(output/"contacts.csv",FIELDS+["dx","dy","distance"],data)
    stats = []
    for (phase,square,direction),values in sorted(groups.items()):
        x,y,r = zip(*values)
        stats.append(dict(phase=phase,square=square,approach=direction,n=len(r),
                          mean_dx=mean(x),mean_dy=mean(y),mean_mm=mean(r),max_mm=max(r),
                          sd_mm=stdev(r) if len(r)>1 else ""))
    write_rows(output/"statistics.csv",list(stats[0]),stats)
    grids = []
    for phase in ("before","after"):
        grid = np.full((10,9),np.nan)
        for i in range(90):
            square = chr(65+i%9)+str(i//9)
            series = [groups[phase,square,d] for d in DIRECTIONS]
            if all(len(v)==3 for v in series):
                grid[i//9,i%9] = mean(r for v in series for _,_,r in v)
        grids.append(grid)
    finite = [v for grid in grids for v in grid.flat if math.isfinite(v)]
    if finite:
        fig, axes = plt.subplots(1,2,figsize=(9,5),layout="constrained")
        for ax,grid,title in zip(axes,grids,("Before","After")):
            im=ax.imshow(grid,vmin=0,vmax=max(finite) or 1,origin="lower")
            ax.set(title=title,xticks=range(9),xticklabels=list("ABCDEFGHI"),yticks=range(10))
            ax.set_facecolor("#dddddd")
        fig.colorbar(im,ax=axes,label="Mean TCP error (mm); grey = incomplete")
        fig.savefig(output/"error-map.png",dpi=160)
        plt.close(fig)
    paired=[]
    for i in range(90):
        a,b=(g[i//9,i%9] for g in grids)
        if math.isfinite(a) and math.isfinite(b):
            paired.append(dict(square=chr(65+i%9)+str(i//9),before_mm=a,after_mm=b,change_mm=b-a))
    write_rows(output/"comparison.csv",["square","before_mm","after_mm","change_mm"],paired)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","summarize"))
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    (prepare if args.action=="prepare" else summarize)(args.source,args.output)
