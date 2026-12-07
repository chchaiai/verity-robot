"""Test the 20-point resolver and a second interpreter reading the saved configuration."""
import copy
import json
import subprocess
import sys
from pathlib import Path
from point_trims import POINTS,Store,initial,target

class Board:
    heights=(15.,18.)
    def compensation_basis(self): return "test-basis"
    def xyz(self,p,z): return (100.+p[0]*21.875,-80.+p[1]*175/9,z)

def run(directory):
    board=Board()
    store=Store(directory)
    doc=store.load(board)
    assert all(not r["enabled"] and r["delta_xyz"]==[0,0,0] for r in doc["points"].values())
    for i,(label,p) in enumerate(POINTS.items(),1):
        old=doc["points"][label]
        row=dict(old,delta_xyz=[i/10,-i/20,i/100],enabled=True,calibrated_at="2026-12-06T00:00:00+00:00")
        store.save_point(label,old,row)
        updated=store.read()
        assert all(updated["points"][k]==v for k,v in doc["points"].items() if k!=label)
        doc=updated
    for y in range(10):
        for x in range(9):
            p=(x,y)
            for z in board.heights:
                base=board.xyz(p,z)
                label=f"{chr(65+x)}{y}"
                actual=target(doc,board,p,base)
                if label not in POINTS: assert actual is base
                else: assert actual==tuple(a+b for a,b in zip(base,doc["points"][label]["delta_xyz"]))
    for label,p in POINTS.items():
        old=doc["points"][label]
        store.save_point(label,old,dict(old,enabled=False))
        after=store.read()
        assert target(after,board,p,board.xyz(p,18))==board.xyz(p,18)
        assert all(after["points"][k]==v for k,v in doc["points"].items() if k!=label)
        store.save_point(label,after["points"][label],old)
    stale=Board()
    stale.compensation_basis=lambda:"new"
    try: target(doc,stale,(0,5),board.xyz((0,5),15))
    except ValueError: pass
    else: raise AssertionError("stale trim applied")
    backup=store.restore(doc,initial(board))
    assert json.loads(backup.read_text(encoding="utf8"))==doc
    store.restore(store.read(),doc)
    result=subprocess.check_output([sys.executable,"-B",__file__,str(directory),"read"],text=True)
    assert json.loads(result)==doc
    return {"adjustable_points":20,"unaffected_points":70,"heights_checked":2,"isolated_edits":20,
            "disable_checks":20,"restart_readback":True,"backup_restore":True,"stale_blocked":True}

if __name__=="__main__":
    root=Path(sys.argv[1])
    print(json.dumps(Store(root).read() if len(sys.argv)>2 else run(root)))
