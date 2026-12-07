import sys,json,runpy
from pathlib import Path
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1];scratch=Path(sys.argv[1]);src=HERE.parent/"视觉自动对弈-20261126-5ca86171"
sys.path.insert(0,str(src));sys.argv=[str(src/"build_vision_replay.py"),str(scratch/"games"),"G:/chess_trainset"]
code=runpy.run_path(sys.argv[0])
np.savez(scratch/"test-faces.npz",**{"p"+str(k):face for k,(face,_) in code["outlines"].items()},
         **{"r"+str(k):rad for k,(_,rad) in code["outlines"].items()})
for name,board in [("blank",code["blank_grid"]()),("first-capture",code["snapshot"](code["moved"](code["EXPECTED"],((1,2),(1,9)))))]:
    cv2.imencode(".png",board)[1].tofile(scratch/"games"/(name+".png"))
sys.path.insert(0,str(BASE/"runs/board90-disc-399ec57e"))
from paths import BASE as old
from fit import inputs
rows,split=inputs();gold=json.loads((old/"reference-boards.json").read_text(encoding="utf8"))
previous=json.loads((BASE/"runs/board90-disc-399ec57e/comparison.json").read_text(encoding="utf8"))["frames"]
(scratch/"val.json").write_text(json.dumps([dict(id=i,path=rows[i]["path"],full=previous[str(i)]["full32"],corners=gold.get(str(i),{}).get("corners")) for i in split["val"]]),encoding="utf8")

