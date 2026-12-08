"""Independent XYZ trims in robot-base millimetres, before inverse kinematics."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from numbers import Real
import json
import math
import msvcrt
import os
from uuid import uuid4

POINTS = {f"{col}{row}": (ord(col)-65,row) for col in "ABCD" for row in range(5,10)}
XY_RADIUS_MM = 20
Z_LIMIT_MM = 12
FILENAME = "xiangqi_point_trims.json"


def triple(value):
    if not isinstance(value,(list,tuple)) or len(value)!=3 or any(
            isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) for x in value):
        raise ValueError("坐标和补偿必须是三个有限数值。")
    return tuple(map(float,value))


def checked_trim(value):
    dx,dy,dz=triple(value)
    if math.hypot(dx,dy)>XY_RADIUS_MM or abs(dz)>Z_LIMIT_MM:
        raise ValueError(f"微调范围为 XY 合计半径 {XY_RADIUS_MM} mm、Z 方向 ±{Z_LIMIT_MM} mm。")
    return dx,dy,dz


def validate(doc):
    if not isinstance(doc,dict) or doc.get("version")!=1 or set(doc.get("points",{}))!=set(POINTS):
        raise ValueError("配置必须包含 A5 至 D9 的全部 20 个指定点。")
    for label,row in doc["points"].items():
        if not isinstance(row,dict) or row.get("id")!=label or type(row.get("enabled")) is not bool:
            raise ValueError("点位编号或启用状态无效。")
        row["base_xyz"] = list(triple(row["base_xyz"]))
        row["delta_xyz"] = list(checked_trim(row["delta_xyz"]))
        if not isinstance(row.get("basis"),str) or not row["basis"]:
            raise ValueError("缺少基础标定标识。")
        if row["calibrated_at"] is not None:
            datetime.fromisoformat(row["calibrated_at"])
        elif row["enabled"] or any(row["delta_xyz"]):
            raise ValueError("校准时间缺失。")
    return doc


def initial(board):
    basis = board.compensation_basis()
    return dict(version=1,points={label:dict(id=label,base_xyz=list(board.xyz(p,board.heights[0])),
        delta_xyz=[0.,0.,0.],enabled=False,calibrated_at=None,basis=basis) for label,p in POINTS.items()})


def current(row,board,square):
    return (row["basis"]==board.compensation_basis()
            and tuple(row["base_xyz"])==tuple(board.xyz(square,board.heights[0])))


def target(doc,board,square,base):
    row=doc["points"].get(f"{chr(65+square[0])}{square[1]}")
    if row is None or not row["enabled"]:
        return base
    if not current(row,board,square):
        raise ValueError(f"{row['id']} 基础标定已变化，请重新复测或停用该点微调。")
    return tuple(a+b for a,b in zip(triple(base),row["delta_xyz"]))


class Store:
    def __init__(self,root):
        self.path=Path(root)/FILENAME

    @contextmanager
    def locked(self):
        with self.path.with_suffix(".lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

    def write(self,doc):
        validate(doc)
        temp=self.path.with_suffix("."+uuid4().hex+".tmp")
        try:
            temp.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
            os.replace(temp,self.path)
        finally:
            temp.unlink(missing_ok=True)

    def read(self):
        try:
            return validate(json.loads(self.path.read_text(encoding="utf-8-sig")))
        except (TypeError,KeyError,AttributeError,OverflowError) as error:
            raise ValueError("点位配置无效。") from error

    def load(self,board):
        if not self.path.exists():
            with self.locked():
                if not self.path.exists():
                    self.write(initial(board))
        return self.read()

    def save_point(self,label,expected,row):
        with self.locked():
            doc=self.read()
            if doc["points"][label]!=expected:
                raise ValueError("此点已被其他窗口修改，请重新选择。")
            doc["points"][label]=row
            self.write(doc)
            if self.read() != doc:
                raise OSError("微调配置写后校验失败。")

    def restore(self,expected,doc):
        validate(doc)
        with self.locked():
            if self.read()!=expected:
                raise ValueError("配置已更改，请重新确认导入。")
            backup=self.path.with_suffix("."+uuid4().hex+".bak.json")
            backup.write_bytes(self.path.read_bytes())
            self.write(doc)
            return backup
def open_panel(panel):
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    from robot.operation_log import event as audit
    owner = panel.owner
    board = owner.board_mapping
    if board is None or panel.mapping_issue() or owner.board_job:
        messagebox.showinfo("指定点位微调","请先锁定棋盘并结束当前动作。",parent=owner.root)
        return
    store = Store(owner.board_store.root)
    try:
        doc = store.load(board)
    except (ValueError,OSError) as e:
        messagebox.showerror("指定点位微调",str(e),parent=owner.root)
        return
    win=tk.Toplevel(owner.root)
    win.title("指定点位微调")
    box=ttk.Frame(win,padding=12)
    box.pack()
    choice=tk.StringVar(win,value="A5")
    label=ttk.Combobox(box,values=tuple(POINTS),textvariable=choice,state="readonly",width=8)
    label.grid(row=0,column=0)
    base=tk.StringVar(win)
    ttk.Label(box,textvariable=base).grid(row=0,column=1,columnspan=3)
    delta=[tk.StringVar(win) for _ in range(3)]
    active=tk.BooleanVar(win)
    for i,axis in enumerate("XYZ"):
        ttk.Label(box,text="Δ"+axis+" (mm)").grid(row=1,column=i)
        limit=Z_LIMIT_MM if axis=="Z" else XY_RADIUS_MM
        ttk.Spinbox(box,textvariable=delta[i],from_=-limit,to=limit,increment=.1,width=9).grid(row=2,column=i)
    ttk.Checkbutton(box,text="启用本点",variable=active).grid(row=2,column=3)
    status=tk.StringVar(win)
    ttk.Label(box,textvariable=status,wraplength=470).grid(row=3,column=0,columnspan=4,sticky="w")
    def refresh(*args):
        nonlocal doc
        doc=store.load(board)
        key=choice.get()
        row=doc["points"][key]
        xyz=board.xyz(POINTS[key],board.heights[0])
        base.set("取子基础 XYZ (mm)   "+", ".join(f"{v:.3f}" for v in xyz))
        for entry,v in zip(delta,row["delta_xyz"]):
            entry.set(str(v))
        active.set(row["enabled"])
        state="尚未校准" if row["calibrated_at"] is None else "上次校准 "+row["calibrated_at"]
        if row["calibrated_at"] and not current(row,board,POINTS[key]):
            state+="  ·  基础标定已变化，须重新验证"
        status.set(state)
    def guard(fn):
        def run(*args):
            audit("trim_action",action=fn.__name__,square=choice.get(),delta=[v.get() for v in delta],enabled=active.get())
            try:
                latest=owner.board_mapping
                if (owner.board_job or latest is None or panel.mapping_issue()
                        or (latest is not board and latest.identity()!=board.identity())):
                    raise ValueError("棋盘或动作状态已变化，请在停稳后重新打开。")
                fn()
            except (ValueError,OSError,KeyError,TypeError,AttributeError) as e:
                audit("trim_rejected",action=fn.__name__,reason=str(e))
                status.set(str(e))
        return run
    def values():
        return checked_trim(tuple(float(v.get()) for v in delta))
    def save(clear=False):
        key=choice.get()
        old=doc["points"][key]
        d=(0.,0.,0.) if clear else values()
        if old["calibrated_at"] and not current(old,board,POINTS[key]) and active.get() and not clear:
            if not messagebox.askyesno("基础标定变化","是否已在新标定下复测并确认这些补偿仍有效？",parent=win):
                return
        nominal=board.xyz(POINTS[key],board.heights[0])
        applied=d if active.get() and not clear else (0.,0.,0.)
        final=tuple(round(a+b,3) for a,b in zip(nominal,applied))
        if not messagebox.askyesno("确认单点修改",f"{key} 基础 XYZ {nominal} mm，保存补偿 {d} mm，最终取子 XYZ {final} mm。保存？",parent=win):
            return
        row=dict(old,delta_xyz=list(d),enabled=bool(active.get()) and not clear)
        # Merely disabling a stale record must not revalidate its old offsets.
        if clear or row["enabled"] or list(d)!=old["delta_xyz"]:
            row.update(base_xyz=list(board.xyz(POINTS[key],board.heights[0])),basis=board.compensation_basis(),
                       calibrated_at=None if clear else datetime.now(timezone.utc).isoformat())
        store.save_point(key,old,row)
        audit("trim_saved",square=key,before=old,after=row)
        refresh()
    def test():
        key=choice.get()
        xyz=board.xyz(POINTS[key],board.heights[0])
        dx,dy,dz=values()
        hover=max(board.heights)+5+Z_LIMIT_MM+dz
        if hover < max(board.heights)+5:
            raise ValueError("候选 Z 超出悬停复测范围。")
        if messagebox.askyesno("悬停复测",f"移开 {key} 棋子。测试位置 XYZ 为 "
                               f"{xyz[0]+dx:.2f}, {xyz[1]+dy:.2f}, {hover:.2f} mm。开始移动？",parent=win):
            expected=doc["points"][key]
            def check_revision():
                if store.read()["points"][key]!=expected:
                    raise ValueError("该点配置已变化，请重新打开复测。")
            panel.action(retest=(POINTS[key],(xyz[0]+dx,xyz[1]+dy,hover),
                                 lambda msg:status.set(msg or "悬停动作结束，请实测吸盘中心。") if win.winfo_exists() else None,check_revision))
    def export():
        path=filedialog.asksaveasfilename(parent=win,defaultextension=".json",initialfile=FILENAME)
        if path:
            dest=Path(path)
            if dest.resolve()==store.path.resolve():
                raise ValueError("请选择独立的备份文件。")
            dest.write_text(json.dumps(store.read(),ensure_ascii=False,indent=2),encoding="utf8")
    def restore():
        path=filedialog.askopenfilename(parent=win,filetypes=[("JSON","*.json")])
        if path:
            incoming=validate(json.loads(Path(path).read_text(encoding="utf-8-sig")))
            if messagebox.askyesno("导入 20 点配置","覆盖当前 20 点配置并保留导入前备份？",parent=win):
                backup=store.restore(doc,incoming)
                refresh()
                status.set("导入前备份："+backup.name)
    for i,(title,fn) in enumerate((("悬停复测",test),("保存本点",save),("清零本点",lambda:save(True)),
                                   ("导出 / 备份",export),("导入",restore))):
        ttk.Button(box,text=title,command=guard(fn)).grid(row=4+i//3,column=i%3,pady=4)
    label.bind("<<ComboboxSelected>>",guard(refresh))
    refresh()
