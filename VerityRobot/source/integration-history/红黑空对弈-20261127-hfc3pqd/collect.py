"""Collect native acceptance receipts and match every probe's PYZ to its candidate."""
import base64,hashlib,json,sys,struct
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from frozen_package import CArchive
stage=Path(sys.argv[1])
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def save(file,data):file.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
def receipt(variant,check,screenshot=None):
    name=variant+"-"+check
    actual=CArchive(stage/(variant+".exe")).read("PYZ-00.pyz")
    assert CArchive(stage/(name+".exe")).read("PYZ-00.pyz")==actual,name
    lines=(stage/(name+".stdout")).read_text(encoding="utf8",errors="replace").splitlines()
    rows=[json.loads(line[3:]) for line in lines if line.startswith("QA ")]
    assert len(rows)==1,name
    if screenshot:
        screens=[json.loads(line[7:]) for line in lines if line.startswith("SCREEN ")]
        assert len(screens)==1 and screens[0][0]==screenshot
        image=base64.b64decode(screens[0][1],validate=True)
        assert image.startswith(b"\x89PNG") and min(struct.unpack(">II",image[16:24]))>=470
        (here/screenshot).write_bytes(image)
    return rows[0]

if __name__=="__main__":
    approval={}
    for variant in ("desktop","fixed"):
        flow=receipt(variant,"flow","对弈窗口.png" if variant=="desktop" else None)
        assert flow["visible_panes"]==2 and not flow["physical_motion"]
        assert len(flow["engine_replies"])==2 and all(len(x)==2 for x in flow["engine_replies"])
        assert flow["flow"][1]["capture"]=="n" and all(f["coordinates"]==90 for f in flow["flow"])
        assert all(flow[k] for k in ("hand_blocks","third_change_blocks","illegal_blocked","wrong_black_landing_retries_without_motion"))
        approval[variant]=dict(sha256=sha(stage/(variant+".exe")),flow=flow)
    live=receipt("desktop","live");ui=receipt("desktop","actualui","实拍开局核对.png");rules=receipt("desktop","rules")
    assert live["points"]==90 and not live["opening"] and live["mismatches"]==["B7","E7"]
    assert ui["coordinates"]==90 and not ui["arm_connected"] and rules["turns"]>=6
    approval["live_frames"]=live;approval["live_window"]=ui;approval["rules"]=rules
    approval["sources"]={p:sha(here/p) for p in ("colour_read.py","fixed_turns.py","disc_grid.py","live_chess.py","pikafish_game.py","colour.onnx","colour.pt")}
    save(here/"验收.json",approval)
    if len(sys.argv)>2 and sys.argv[2]=="validation":
        data=receipt("desktop","data")
        assert data["frames"]==135 and len(data["cases"])==135 and data["full"]==70
        save(here/"本人验证集.json",data)
    print("Verified",list(approval)[:2],live["mismatches"],rules["turns"])

