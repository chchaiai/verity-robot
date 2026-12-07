"""Make reversible replay fixtures only from owner training/validation photos."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1];sys.path.insert(0,str(BASE/"runs/board90-disc-399ec57e"))
from paths import BASE as OLD
from board import GRID,CORNERS,plane,read_image
from fit import inputs,fit_geometry
def main(scratch):
    rows,split=inputs()
    ref=json.loads((OLD/"reference-boards.json").read_text(encoding="utf8"))
    stamps={}
    for i in (228,229,230):
        assert i in split["val"];stamps[i]=str(rows[i]["path"])
    assert 98 in split["train"]
    raw=read_image(rows[98]["path"]);H=fit_geometry(rows[98])
    nominal=np.float32([[31.9375,31.9375],[479.0625,31.9375],[479.0625,479.0625],[31.9375,479.0625]])
    mat=plane(nominal)
    board=cv2.warpPerspective(raw,mat@np.linalg.inv(H),(512,512),borderMode=cv2.BORDER_REPLICATE)
    def xy(i):
        x,y=GRID[i]
        return (round(float(31.9375+x*(447.125/8))),round(float(31.9375+y*(447.125/9))))
    def moved(image,a,b):
        picture=image.copy()
        sx,sy=xy(a);dx,dy=xy(b)
        # Move the photographed face, replacing its source with the original empty crossing.
        yy,xx=np.mgrid[-24:25,-27:28]
        picture[sy+yy,sx+xx]=image[dy+yy,dx+xx]
        picture[dy+yy,dx+xx]=image[sy+yy,sx+xx]
        return picture
    red=moved(board,27,36);black=moved(red,88,69)
    # H9 is column 7 on row 9; G7 is column 6 on row 7.
    for name,im in [("opening",board),("red",red),("black",black)]:
        cv2.imencode(".png",im)[1].tofile(scratch/("replay-"+name+".png"))
    previous=json.loads((BASE/"runs/board90-disc-399ec57e/comparison.json").read_text(encoding="utf8"))["frames"]
    singles=[dict(index=i,path=rows[i]["path"],full=previous[str(i)]["full32"],was_exact=previous[str(i)]["new_exact"]) for i in split["val"]]
    (scratch/"frames.json").write_text(json.dumps(dict(validation=stamps,singles=singles,training=str(rows[98]["path"]),truth=ref["230"]["cells"])),encoding="utf8")
if __name__=="__main__":main(Path(sys.argv[1]))

