"""Run save and reopen in separate Tk processes against an isolated settings directory."""
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk,messagebox
from types import SimpleNamespace
import numpy as np
import point_trims as trims
from test_point_trims import Board

class NumericBoard(Board):
    def xyz(self,p,z):
        x,y,z=super().xyz(p,z)
        return np.float64(x),np.float32(y),z

def check(root,mode):
    board=NumericBoard()
    store=trims.Store(root)
    owner=SimpleNamespace(board_mapping=board,board_store=SimpleNamespace(root=root),
                          board_job=None,root=tk.Tk())
    owner.root.withdraw()
    messagebox.askyesno=lambda *a,**kw:True
    try:
        trims.open_panel(SimpleNamespace(owner=owner,mapping_issue=lambda:None))
        win=next(iter(owner.root.children.values()))
        body=next(iter(win.children.values()))
        widgets=list(body.children.values())
        edits=[w for w in widgets if isinstance(w,ttk.Spinbox)]
        enabled=next(w for w in widgets if isinstance(w,ttk.Checkbutton))
        if mode=="save":
            for widget,value in zip(edits,(15,0,-5)):
                widget.delete(0,"end")
                widget.insert(0,str(value))
            enabled.invoke()
            next(w for w in widgets if isinstance(w,ttk.Button) and w.cget("text")=="保存本点").invoke()
        else:
            assert [float(w.get()) for w in edits]==[15.,0.,-5.]
            assert enabled.instate(["selected"])
        doc=store.read()
        assert doc["points"]["A5"]["calibrated_at"]
        assert doc["points"]["A5"]["enabled"]
        assert doc["points"]["A5"]["delta_xyz"]==[15.,0.,-5.]
        assert trims.target(doc,board,(0,5),(122.5,9.722,21.333))==(137.5,9.722,16.333)
        for value in [(20,0,-12),(12,16,12)]: assert trims.checked_trim(value)==value
        for value in [(20,.1,0),(0,0,-12.01),(True,0,0),(float("nan"),0,0)]:
            try: trims.checked_trim(value)
            except ValueError: continue
            raise AssertionError(value)
        print(mode,doc["points"]["A5"]["delta_xyz"])
    finally:
        owner.root.destroy()
if __name__=="__main__":
    check(Path(sys.argv[1]),sys.argv[2])
