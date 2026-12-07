"""Local operation history. A separate daily file per process avoids inter-process writes."""
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from threading import Lock

_lock=Lock()

def event(kind,**fields):
    try:
        now=datetime.now().astimezone()
        directory=Path(os.environ["LOCALAPPDATA"])/"VerityRobot"/"logs"/"operations"
        row=dict(time=now.isoformat(timespec="milliseconds"),event=kind,**fields)
        with _lock:
            directory.mkdir(parents=True,exist_ok=True)
            with (directory/f"{now:%Y-%m-%d}-{os.getpid()}.jsonl").open("a",encoding="utf8") as stream:
                stream.write(json.dumps(row,ensure_ascii=False,default=str)+"\n")
    except (OSError,ValueError,KeyError) as error:
        logging.getLogger("Robot").warning("operation log: %s",error)

def attach(root):
    import tkinter as tk
    root=root._root()
    if getattr(root,"_operation_audit",False):
        return
    root._operation_audit=True
    def observe(e):
        w=e.widget
        try:
            cls=w.winfo_class()
            fields=dict(widget=str(w),control=cls,window=w.winfo_toplevel().title(),
                        gesture=str(e.type),x=e.x,y=e.y)
            if "text" in w.keys():
                fields["label"]=str(w.cget("text"))[:160]
            if cls in ("TCombobox","Spinbox","TSpinbox","Listbox") and hasattr(w,"get") and cls!="Listbox":
                fields["value"]=w.get()
            if "state" in w.keys():fields["state"]=str(w.cget("state"))
            event("ui_input",**fields)
        except (AttributeError,tk.TclError):
            pass
    def mapped(e):
        widget=e.widget
        if not hasattr(widget,"keys") or getattr(widget,"_audit_invoke",False):
            return
        try:
            if widget.winfo_class() not in ("TButton","Button","TCheckbutton","Checkbutton",
                    "Radiobutton","TRadiobutton","Menu"):
                return
            def invoked(command,mode):
                words=widget.tk.splitlist(command)
                if len(words)<2 or words[1]!="invoke":
                    return
                try:
                    label=(widget.entrycget(words[2],"label") if widget.winfo_class()=="Menu"
                           else str(widget.cget("text")))
                    event("ui_invoke",feature=label,window=widget.winfo_toplevel().title(),widget=str(widget))
                except tk.TclError:
                    pass
            callback=widget.register(invoked)
            widget.tk.call("trace","add","execution",str(widget),"enter",callback)
            widget._audit_invoke=True
        except tk.TclError:
            pass
    root.bind_all("<Map>",mapped,add="+")
    for sequence in ("<ButtonPress-1>","<KeyPress-Return>","<KeyPress-space>","<<ComboboxSelected>>","<<ListboxSelect>>"):
        root.bind_all(sequence,observe,add="+")
def display_line(row):
    kind=row.get("event","")
    labels={"ui_input":"界面操作","ui_invoke":"调用功能","hover_requested":"请求悬停",
            "hover_denied":"悬停未启动","hover_finished":"悬停结束","controller_transition":"控制器",
            "task_released":"任务释放","hover_usb_reply":"USB 回包","hover_vision_retry":"重新识别",
            "operator_dialog":"现场确认","vacuum_operator_confirmed":"泵阀已现场确认",
            "trim_action":"点位微调","trim_saved":"已保存微调","trim_rejected":"微调未执行",
            "pump_command":"泵阀指令","pump_reset_written":"已发送泵阀复位"}
    parts=[f"[{str(row.get('time',''))[11:19]}] {labels.get(kind,kind)}"]
    for key in ("window","feature","label","operation","action","square","value","title","reply","command"):
        if row.get(key):parts.append(str(row[key]))
    if kind=="ui_input" and not row.get("label"):
        parts.append(str(row.get("control","")))
    if kind=="controller_transition":
        parts.append(f"{row.get('before')} → {row.get('after')} ({row.get('transition')})")
    for key,label in (("xyz","目标 XYZ"),("delta","ΔXYZ"),("reason","原因"),("error","结果")):
        if row.get(key):parts.append(f"{label} {row[key]}")
    if "accepted" in row:parts.append("已确认" if row["accepted"] else "已取消")
    if kind=="trim_saved":parts.append(f"ΔXYZ {row.get('after',{}).get('delta_xyz')}")
    if row.get("task_id"):parts.append(f"任务 {row['task_id'][:8]}")
    return "  ".join(parts).replace("\n"," ")


class OperationTail:
    def __init__(self,directory):
        self.directory=Path(directory)
        self.positions={}
        self.started=False

    def read(self):
        rows=[]
        today=datetime.now().date().isoformat()
        for path in sorted(self.directory.glob(today+"-*.jsonl")):
            try:
                with path.open("rb") as stream:
                    size=stream.seek(0,2)
                    pos=self.positions.get(path,0)
                    if not self.started and size>16384:
                        stream.seek(size-16384)
                        stream.readline()
                    else:
                        stream.seek(pos if pos<=size else 0)
                    for _ in range(100):
                        start=stream.tell()
                        line=stream.readline()
                        if not line.endswith(b"\n"):
                            stream.seek(start)
                            break
                        try:
                            row=json.loads(line)
                            if isinstance(row,dict):rows.append(row)
                        except (ValueError,UnicodeError):
                            continue
                    self.positions[path]=stream.tell()
            except OSError:
                continue
        self.started=True
        return [display_line(row) for row in sorted(rows,key=lambda r:str(r.get("time","")))]


def show_in_controller(widget):
    if getattr(widget,"_operations_visible",False):
        return
    widget._operations_visible=True
    tail=OperationTail(Path(os.environ["LOCALAPPDATA"])/"VerityRobot"/"logs"/"operations")
    def refresh():
        lines=tail.read()
        if lines:
            follow=widget.yview()[1]>=.999
            widget.insert("end","\n".join(lines)+"\n")
            if follow:widget.see("end")
        widget.after(500,refresh)
    widget.after_idle(refresh)
