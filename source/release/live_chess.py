"""Display the confirmed Xiangqi position in the original detection window."""
from collections import deque
from types import SimpleNamespace
import threading
import time
import cv2
import tkinter as tk
from tkinter import ttk
import numpy as np
from robot import chess, manual_chess as manual
from robot.fixed_turns import FrameFeed
from robot.full_game import A4CalibrationStore, ConfirmedSession, board_evidence, projected_grid, stable_a4_calibration
from robot.chess_transfer import Settings
from robot.pickup_height import PickupHeight
from robot.position_setup import configured as cloud_configured
from robot.manual_chess import PIECES, square_name
from robot.vision_chess import legal_plays, opening_positions
from robot.snapshot_vision import VisionUncertain, board_transform, locate_board, rectify

OPENING = chess.Position(chess.initial,0)
SHEET = "#fcf5e6"
INK = "#2e302b"
RED = "#a02c28"
GREEN = "#007266"


def coord(point):
    return square_name(point).upper()


def move_text(piece, source, target):
    return ("红" if piece.isupper() else "黑") + PIECES[piece] + "  " + coord(source) + " → " + coord(target)


PREVIEW_PHASES = ("opening", "starting", "paused", "error")


def preview_layout(states, reference, plays):
    """Draw observed squares and infer a move only from a unique legal candidate."""
    expected = lambda piece: 1 if piece.isupper() else 2
    visible = {p:side for p,side in states.items() if side in (1,2)}
    if not visible:
        return {}
    candidates = []
    if len(states) == 90:
        for origin, target in plays:
            piece=reference.get(origin)
            if piece is None or states.get(origin) != 0 or states.get(target) != expected(piece):
                continue
            trial = reference.copy()
            trial[target] = trial.pop(origin)
            if all(side == 3 or side == (expected(trial[p]) if p in trial else 0)
                   for p,side in states.items()):
                candidates.append(trial)
    if len(candidates) == 1:
        return {point:candidates[0][point] for point in visible}
    return {
        point: reference[point] if point in reference and expected(reference[point]) == side
        else "+" if side == 1 else "-"
        for point,side in visible.items()
    }


class LiveGame:
    def __init__(self):
        self.cells = opening_positions(OPENING)
        self.phase = "opening"
        self.hint = ""
        self.legal = ()
        self.selected = self.lift = None
        self.red_move = self.black_move = None
        self.turns = 0
        self.confirmed = False
        self.retry = None
        self.retry_waiting = False
        self.coordinates = {}
        self.setup_missing = {}
        self.opening_edits = {}
        self.setup_side = ""
        self.setup_black = False
        self.human_black = False
        self.nozzle = None
        self.move_order = []
        self.machine_pending = False

    def event(self, kind, data):
        if kind == "sides":
            self.human_black = data
        elif kind == "nozzle":
            self.nozzle = data
        elif kind == "scanning":
            self.phase,self.hint,self.retry = "starting",data,None
            self.setup_missing.clear()
        elif kind == "coordinates":
            self.coordinates = data
        elif kind == "recovering":
            self.hint,cells = data
            self.cells = cells.copy()
            self.phase,self.retry,self.retry_waiting = "paused","retry",False
            self.nozzle = None
        elif kind == "notice":
            self.hint, action = data
            if self.phase == "paused" and self.retry_waiting and action is None:
                return
            self.retry_waiting = False
            self.retry = action
            if action == "retry" and self.phase in ("black","verify"):
                self.phase = "paused"
                self.nozzle = None
        elif kind == "lift":
            self.lift = data
        elif kind == "ready":
            if self.machine_pending and self.black_move:
                self.move_order.append(self.black_move)
                self.machine_pending=False
            position, legal = data if self.human_black else (data,legal_plays(data))
            self.cells = opening_positions(position)
            self.legal = legal
            self.phase = "red"
            self.hint = ""
            self.selected = self.lift = None
            self.confirmed = True
            self.retry = False
        elif kind == "red":
            (a,b), position = data
            self.red_move = a,b,self.cells[a]
            self.move_order.append(self.red_move)
            self.black_move = None
            self.cells = opening_positions(position)
            self.legal = ()
            self.turns += 1
            self.phase, self.hint = "think","已记下红方走法，正在计算黑方应手。"
            self.selected = self.lift = None
        elif kind == "black":
            (a,b), position = data
            self.black_move = a,b,manual.piece_at(position,a)
            self.machine_pending=True
            self.phase, self.hint = "black","等待取棋中心确认，请将手移开。"
        elif kind == "setup":
            cells, black, missing = data
            self.cells = cells.copy()
            self.setup_missing = missing.copy()
            self.setup_side = "黑方先走" if black else "红方先走"
            self.setup_black = black
            self.phase = "setup"
            self.hint = self.setup_hint()
            self.retry = "confirm_setup"
        elif kind == "step":
            label, cells = data
            self.phase, self.hint, self.retry = "black", label, None
            if cells is not None:
                self.cells = cells.copy()
        elif kind == "verify":
            self.phase,self.hint = "verify","请等相机核对黑棋的起点和落点。"
        elif kind in ("end","error"):
            self.phase,self.hint = kind,data
            self.nozzle = None
            self.selected = self.lift = None
            self.retry = False

    def marks(self):
        point = self.lift or self.selected
        targets = {b for a,b in self.legal if a==point} if self.phase=="red" else set()
        return point,targets

    def summary(self, located):
        if self.phase == "opening":
            if not located:
                return "等待棋盘入镜", "请让棋盘四角完整入镜。"
            return "准备开局", ""
        human = "黑方" if self.human_black else "红方"
        machine = "红方" if self.human_black else "黑方"
        titles = {
            "starting":"识别棋局", "setup":"核对当前局面", "red":f"轮到{human}", "think":f"{machine}思考中",
            "black":f"{machine}走棋中", "verify":f"核对{machine}落点", "paused":"机械臂已暂停",
            "error":"对弈暂停", "end":"对局结束", "stopping":"正在结束对弈",
        }
        hint = self.hint
        if self.phase == "red" and hint in (
                "请走红棋，放稳后移开手。", "等待落子稳定，请只走一枚红棋。"):
            hint = ""
        elif self.phase in ("think", "verify", "stopping"):
            hint = ""
        elif self.phase == "black" and not self.retry and not hint.startswith(("取走被吃", "放入")):
            hint = ""
        return titles[self.phase], hint

    def setup_hint(self):
        if self.setup_missing:
            names="、".join(coord(p) for p in sorted(self.setup_missing)[:8])
            return f"点击待核对棋格选择棋种（{names}）"
        return "点棋子可纠正棋种"

    def move_line(self):
        move = self.black_move or self.red_move
        if move is None:
            return ""
        source,target,piece = move
        pending = self.black_move is not None and self.phase in ("black","verify","paused","error")
        prefix = "本步" if pending else "上一步"
        number=len(self.move_order)+(1 if self.machine_pending else 0)
        lines=[f"{prefix}  {move_text(piece, source, target)}  · 第 {number} 手"]
        prior=self.move_order[-1] if self.machine_pending and self.move_order else self.move_order[-2] if len(self.move_order)>=2 else None
        if prior:
            lines.append(f"第 {number-1} 手  {move_text(prior[2], *prior[:2])}")
        return "\n".join(lines)



class BoardPanel:
    def __init__(self, owner):
        self.owner = owner
        self.game = LiveGame()
        self.visible = False
        self.key = None
        self.display_cells = {}
        root = owner.root
        self.stage = ttk.Frame(root)
        self.stage.grid_propagate(False)
        self.stage.rowconfigure(0, weight=1)
        self.stage.columnconfigure(0, weight=3, uniform="views")
        self.stage.columnconfigure(1, weight=2, uniform="views")
        left=ttk.Frame(self.stage,padding=(10,6));left.grid(row=0,column=0,sticky="nsew")
        left.columnconfigure(0,weight=1);left.rowconfigure(1,weight=1)
        bar=ttk.Frame(left);bar.grid(row=0,column=0,sticky="ew",pady=(0,6))
        ttk.Label(bar,text="相机",font=("Microsoft YaHei UI",13,"bold")).pack(side="left")
        self.selector=ttk.Combobox(bar,width=21,state="readonly");self.selector.pack(side="left",padx=7)
        self.selector.bind("<<ComboboxSelected>>",lambda _:owner.pick_camera(self.selector.get()))
        self.calibration = ttk.Label(bar,text="A4 已自动标定",foreground=GREEN)
        self.capture_stats = deque(maxlen=300)
        self.display_stats = deque(maxlen=300)
        self.last_image = None
        self.last_timing = None
        self.connecting = False
        self.animation = None
        self.animation_pending = False
        self.camera = tk.Label(left, bg="#191b1b", bd=0,text="等待相机画面",fg="#d9dfdb")
        self.camera.grid(row=1, column=0, sticky="nsew");self.camera._game_owner=owner
        side = ttk.Frame(self.stage, padding=(12, 5, 8, 4))
        side.grid(row=0, column=1, sticky="nsew")
        side.columnconfigure(0, weight=1)
        side.rowconfigure(2, weight=1)
        self.head = ttk.Label(side, font=("Microsoft YaHei UI", 15, "bold"), foreground=GREEN)
        self.head.grid(row=0, column=0, sticky="w", pady=(3, 1))
        self.record = ttk.Label(side, font=("Microsoft YaHei UI", 11), foreground=INK)
        self.record.grid(row=1, column=0, sticky="w", pady=(0, 4))
        self.canvas = tk.Canvas(side, bg=SHEET, highlightthickness=0, width=1, height=1, takefocus=True)
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Escape>", lambda e: self.choose(None))
        self.canvas.bind("<Key>", self.key_select)
        self.cursor = (4,3)
        self.hint = ttk.Label(side, justify="left", wraplength=300)
        self.hint.grid(row=3, column=0, sticky="ew")
        self.detail = ttk.Label(side, justify="left", foreground="#384b4a")
        self.detail.grid(row=4, column=0, sticky="w")
        self.button = ttk.Button(side,text="开始对局",command=self.action)
        self.button.grid(row=5,column=0,sticky="w",pady=(4,0))
        self.button.grid_remove()
        self.stop=ttk.Button(side,text="结束对局",command=lambda:owner.disconnect_robot(end_game=True))
        self.stop.grid(row=5,column=0,sticky="e",pady=(4,0));self.stop.grid_remove()
        self.role=ttk.Combobox(side,values=("我执红","我执黑"),state="readonly",width=9)
        self.role.current(0)
        self.role.grid(row=5,column=0,sticky="e",pady=(4,0))
        self.position_turn=ttk.Combobox(side,values=("红方走","黑方走"),state="readonly",width=9)
        self.position_turn.grid(row=6,column=0,sticky="w")
        self.position_turn.grid_remove()
        self.cloud=tk.BooleanVar(master=side,value=False)
        self.cloud_toggle=ttk.Checkbutton(side,text="腾讯云复核棋子",variable=self.cloud)
        self.cloud_toggle.grid(row=6,column=0,sticky="w")
        self.cloud_toggle.grid_remove()
        self.nozzle=ttk.Label(side, text="吸嘴目标  — mm",foreground="#384b4a")
        self.nozzle.grid(row=7,column=0,sticky="w",pady=(4,0))
        self.last_setup = None
        self.pickup_height = PickupHeight(manual.robot_master.ROOT)
        self.transfer_settings = Settings(manual.robot_master.ROOT)
        side.bind("<Configure>", lambda e:self.hint.configure(wraplength=max(100,e.width-24)))
        self.stage.bind("<Configure>", self.fit)
        self.camera.after(16, self.render_latest)

    def render_latest(self):
        owner = self.owner
        if owner.closed:
            return
        timing = self.last_timing
        if self.visible and timing is not None and timing[1] is not self.last_image:
            owner.render_chess_preview(timing[1])
        self.camera.after(16, self.render_latest)

    def show(self, yes):
        if yes == self.visible:
            return
        self.visible = yes
        root, panel = self.owner.root, self.owner.panel
        if yes:
            width = min(1040, max(640, root.winfo_screenwidth()-130))
            height = min(540, max(295, root.winfo_screenheight()-285))
            self.stage.configure(width=width, height=height)
            self.stage.grid(row=0, column=0, columnspan=3, sticky="nsew")
            root.grid_columnconfigure(1, weight=1)
            root.grid_rowconfigure(0, weight=1)
            panel.grid_remove()
            panel._board_view = self.camera
        else:
            self.stage.grid_remove()
            panel.grid(in_=root, row=0, column=1, sticky="ew")
            panel._board_view = None
            self.camera.configure(image="")
            self.camera.pyimage1 = None
            self.game = LiveGame()
            self.key = None

    def fit(self, event):
        if self.visible:
            self.camera._board_size = max(64, event.width*3//5-2), max(64,event.height-2)

    def click(self, event):
        self.canvas.focus_set()
        x,y,step = self.geometry()
        p = round((event.x-x)/step),round((event.y-y)/step)
        self.choose(p)

    def key_select(self, event):
        dxdy = {"Left":(-1,0),"Right":(1,0),"Up":(0,-1),"Down":(0,1)}
        if event.keysym in dxdy:
            x,y = self.cursor
            dx,dy = dxdy[event.keysym]
            self.cursor = min(8,max(0,x+dx)),min(9,max(0,y+dy))
            self.draw()
        elif event.keysym in ("Return","space"):
            self.choose(self.cursor)

    def choose(self, point):
        g = self.game
        valid = point is not None and 0<=point[0]<9 and 0<=point[1]<10
        g.selected = point if valid else None
        self.key = None
        self.draw()
        if not valid or g.phase not in ("opening","setup") or not self.owner.chess_board_ready:
            return
        piece = self.display_cells.get(point)
        side = (1 if piece=="+" or (piece and piece.isupper()) else
                2 if piece=="-" or (piece and piece.islower()) else 0)
        menu = tk.Menu(self.canvas, tearoff=False)
        menu.add_command(label="空格", command=lambda: self.assign_kind(point,None))
        for group, title in ((1,"红方"),(2,"黑方")):
            submenu = menu if side==group else tk.Menu(menu,tearoff=False)
            for kind in ("RNBAKCP" if group==1 else "rnbakcp"):
                submenu.add_command(label=PIECES[kind], command=lambda k=kind: self.assign_kind(point,k))
            if submenu is not menu:
                menu.add_cascade(label=title,menu=submenu)
        x,y,step = self.geometry()
        try:
            menu.tk_popup(self.canvas.winfo_rootx()+round(x+point[0]*step),
                          self.canvas.winfo_rooty()+round(y+point[1]*step))
        finally:
            menu.grab_release()

    def assign_kind(self, point, kind):
        g = self.game
        if g.phase == "opening":
            g.opening_edits[point] = kind
        elif g.phase == "setup":
            if kind is None:
                g.cells.pop(point,None)
            else:
                g.cells[point] = kind
            g.setup_missing.pop(point,None)
            g.hint = g.setup_hint()
        self.key=None
        self.refresh()

    def geometry(self):
        w,h = self.canvas.winfo_width(),self.canvas.winfo_height()
        step = max(1,min((w-32)/9,(h-24)/10))
        return (w-8*step)/2,(h-9*step)/2+3,step

    def draw(self):
        c,g = self.canvas,self.game
        c.delete("all")
        left,top,step = self.geometry()
        if step < 8:
            return
        def xy(p):
            return left+p[0]*step,top+p[1]*step
        def line(a,b,**opts):
            return c.create_line(*xy(a),*xy(b),**opts)
        grid = "#a99573"
        small = ("Segoe UI",-max(9,round(step*.30)))
        for row in range(10):
            line((0,row),(8,row), fill=grid)
            x,y=xy((0,row))
            c.create_text(x-step*.70,y,text=row,fill="#635744",font=small)
        for col in range(9):
            line((col,0),(col,4),fill=grid)
            line((col,5),(col,9),fill=grid)
            if col in (0,8):
                line((col,4),(col,5),fill=grid)
            x,y=xy((col,0))
            c.create_text(x,y-step*.68,text=coord((col,0))[0],fill="#635744",font=small)
        for row in (0,7):
            line((3,row),(5,row+2),fill=grid)
            line((5,row),(3,row+2),fill=grid)
        c.create_text(*xy((4,4.5)), text="楚 河          汉 界", font=("Microsoft YaHei UI",-max(10,round(step*.38))), fill="#87775c")
        focus,targets = g.marks()
        animation = self.animation
        if animation:
            origin, destination, start = animation
            progress = min(1.0, (time.monotonic() - start) / .20)
            if progress >= 1:
                self.animation = animation = None
            elif not self.animation_pending:
                self.animation_pending = True
                self.canvas.after(17, self.draw_animation)
        for p,piece in self.display_cells.items():
            x,y = xy(p)
            if animation and p == destination:
                u,v = xy(origin)
                x,y = u + (x-u)*progress, v + (y-v)*progress
            r=step*.405
            color = RED if piece.isupper() or piece == "+" else INK
            c.create_oval(x-r,y-r,x+r,y+r,fill="#fffaf0",outline=color,width=2)
            c.create_text(x,y,text={"+":"红","-":"黑","?":"?"}.get(piece, PIECES.get(piece)),fill=color,font=("Microsoft YaHei UI",-max(10,round(step*.56)),"bold"))
        for p in targets | ({focus} if focus else set()):
            x,y = xy(p)
            r=step*(.45 if p==focus or p in self.display_cells else .10)
            c.create_oval(x-r,y-r,x+r,y+r,outline=GREEN,width=2,fill="" if r>step*.2 else GREEN)
        mark = g.black_move or g.red_move
        if mark and g.phase not in PREVIEW_PHASES :
            a,b,_ = mark
            x,y = xy(a)
            u,v = xy(b)
            length = max(1,((u-x)**2+(v-y)**2)**.5)
            dx,dy=(u-x)/length,(v-y)/length
            r=step*.42
            c.create_oval(x-r,y-r,x+r,y+r,outline=GREEN,width=2,dash=(3,2))
            pending = bool(g.black_move and g.phase in ("black","verify","paused"))
            c.create_line(x+dx*r,y+dy*r,u-dx*r,v-dy*r,fill=GREEN,width=3,arrow="last",
                          dash=(4,3) if pending else (), tags=("last_move",))
            c.create_rectangle(u-r,v-r,u+r,v+r,outline=GREEN,width=2)
        if c.focus_get() is c:
            x,y=xy(self.cursor)
            r=step*.48
            c.create_rectangle(x-r,y-r,x+r,y+r,outline="#526b87",dash=(2,2))



    def draw_animation(self):
        self.animation_pending = False
        if self.canvas.winfo_exists() and self.visible:
            self.draw()

    def animate(self, before, after):
        if before == after:
            return
        removed = [point for point in before if point not in after]
        landing = [point for point in after if after[point] != before.get(point)]
        if len(removed) == len(landing) == 1 and before[removed[0]] == after[landing[0]]:
            self.animation = removed[0], landing[0], time.monotonic()
        else:
            self.animation = None

    def action(self, start_position=None):
        w,g = self.owner,self.game
        if not w.board_job and getattr(w,"camera_calibration_issue",""):
            self.refresh()
            return
        if not w.connect_flag:
            if not w.chess_board_ready or self.connecting:
                return
            self.connecting = True
            w.game_message = "正在检查机械臂连接。"
            def linked(ok):
                self.connecting = False
                if w.closed:
                    return
                if ok is True:
                    w.game_message = ""
                    self.action(start_position)
                else:
                    w.game_message = ok if isinstance(ok,str) else "请先在机械臂控制窗口连接设备并开启「下棋&抓取」。"
                self.refresh()
            w.background(lambda: w.connect_robot(2), linked, linked)
            self.refresh()
            return
        if g.retry and w.board_job:
            if g.retry_waiting:
                return
            if g.retry == "confirm_setup":
                if g.setup_missing:
                    return
                w.position_draft = g.cells.copy()
                w.position_black = self.position_turn.get()=="黑方走"
            if g.retry in ("retry","resume"):
                g.retry_waiting = True
            else:
                g.retry = False
            w.board_job[1].set()
            self.refresh()
            return
        if w.board_job is not None or g.phase not in ("opening","error","end") or not w.chess_board_ready:
            return
        if start_position is None:
            start_position=(None,self.cloud.get(),self.role.get()=="我执黑",g.opening_edits.copy())
        epoch = w.live_epoch
        self.game = g = LiveGame()
        self.last_setup = None
        g.human_black=bool(len(start_position)>2 and start_position[2])
        g.phase,g.hint="starting","请保持盘面静止并移开手。"
        cancelled, recheck = threading.Event(),threading.Event()
        w.board_job = cancelled,recheck
        w.position_draft = None
        last_lift = [object()]

        def emit(kind, data):
            if kind=="lift":
                if last_lift[0]==data:
                    return
                last_lift[0]=data
            def deliver(_):
                if w.live_epoch==epoch and not w.closed and not cancelled.is_set():
                    old_cells = self.game.cells.copy()
                    self.game.event(kind,data)
                    if kind=="setup":
                        self.position_turn.current(1 if self.game.setup_black else 0)
                    next_cells = self.game.cells
                    self.animate(old_cells, next_cells)
            w.events.put((deliver,None))

        def run():
            try:
                ConfirmedSession(w,cancelled,recheck,emit,start_position).run()
                return ""
            except Exception as error:
                return str(error)

        def finished(message):
            if w.board_job is None or w.board_job[0] is not cancelled:
                return
            w.board_job = None
            if w.board_close_after:
                w.close()
            elif w.board_leaving:
                w.board_finish_leave()
            elif w.live_epoch==epoch and not w.closed:
                if message:
                    self.game.event("error",message)
        w.background(run,finished,finished)
        self.refresh()

    def refresh(self):
        w,g=self.owner,self.game
        for widget in w.root.grid_slaves():
            if widget is not self.stage:widget.grid_remove()
        choices=tuple(getattr(w,"_camera_choices",{}))
        if tuple(self.selector.cget("values"))!=choices:self.selector.configure(values=choices)
        if w.camera_label_now:self.selector.set(w.camera_label_now)
        self.selector.configure(state="disabled" if w.board_job else "readonly")
        a4_status = getattr(w,"camera_calibration_status","")
        if a4_status:
            self.calibration.configure(text=a4_status)
        if a4_status and not self.calibration.winfo_manager():
            self.calibration.pack(side="left")
        elif not a4_status and self.calibration.winfo_manager():
            self.calibration.pack_forget()
        head,hint=g.summary(w.chess_board_ready)
        a4_issue = getattr(w,"camera_calibration_issue","")
        if a4_issue and not w.board_job:hint=a4_issue
        elif w.game_message:hint=w.game_message
        elif g.phase == "opening" and not w.detect_flag:
            camera_status = w.status.get()
            if any(word in camera_status for word in ("无法", "失败", "断开")):
                hint = camera_status
        elif g.phase == "opening" and w.opening_hint.startswith("开局待核对"):
            hint = w.opening_hint + "。点击棋格可纠正。"
        actions = {"retry":"继续对弈","resume":"继续对弈","confirm_setup":"确认局面"}
        text="正在复核…" if g.retry and g.retry_waiting else actions.get(g.retry,"开始对局")
        enabled=bool((g.retry and not g.setup_missing and not g.retry_waiting) or
                     (w.board_job is None and w.chess_board_ready and not self.connecting and not a4_issue))
        selected=g.lift or g.selected
        is_preview = g.phase in PREVIEW_PHASES
        positions=w.preview_points if is_preview else g.coordinates
        if is_preview:
            legal = g.legal if g.confirmed else legal_plays(OPENING)
            self.display_cells = preview_layout(w.preview_states, g.cells, legal)
            if g.phase == "opening":
                for point,kind in g.opening_edits.items():
                    if kind is None:
                        self.display_cells.pop(point,None)
                    else:
                        self.display_cells[point] = kind
                if g.opening_edits and not w.game_message and not a4_issue:
                    hint = "已记录棋子纠正。开始对局时按当前实物盘面复核。"
            if self.display_cells and g.phase in ("paused","error"):
                head += " · 盘面预览"
        else:
            self.display_cells = g.cells | {p:{0:"?",1:"+",2:"-"}[side] for p,side in g.setup_missing.items()}
        if selected is not None and selected in positions:
            pt,xyz,measured=positions[selected]
            kind=g.cells.get(selected,".")
            what=("红" if kind.isupper() else "黑")+PIECES[kind] if kind!="." else "空点"
            if is_preview:
                piece = self.display_cells.get(selected)
                if piece in PIECES:
                    what=("红" if piece.isupper() else "黑")+PIECES[piece]
                elif g.phase=="opening" and selected in g.opening_edits:
                    what="空点"
                else:
                    what=("空点","红子","黑子","待核对")[w.preview_states.get(selected,0)]
            detail=f"{coord(selected)}　{what}　{'棋心' if measured else '交点'} ({pt[0]:.0f}, {pt[1]:.0f}) px｜棋格 ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) mm"
        else:
            detail = ""
        move = g.move_line()
        visible=bool(g.retry or (w.board_job is None and w.chess_board_ready))
        key=(head,hint,text,enabled,visible,bool(w.board_job),detail,move,g.phase,tuple(sorted(self.display_cells.items())),g.red_move,g.black_move,selected,g.turns,g.nozzle)
        if key==self.key:return
        self.key=key
        is_red=((g.phase=="red" and not g.human_black) or
                (g.phase in ("think","black","verify") and g.human_black))
        color=RED if is_red else INK if g.phase in ("red","think","black","verify") else GREEN
        self.head.configure(text=head,foreground=color)
        for label, value in ((self.record,move),(self.hint,hint),(self.detail,detail)):
            label.configure(text=value)
            label.grid() if value else label.grid_remove()
        self.button.configure(text=text,state="normal" if enabled else "disabled")
        self.button.grid() if visible else self.button.grid_remove()
        self.stop.grid() if w.board_job else self.stop.grid_remove()
        choosing = w.board_job is None
        self.role.grid() if choosing else self.role.grid_remove()
        self.position_turn.grid() if g.phase=="setup" else self.position_turn.grid_remove()
        self.cloud_toggle.grid() if choosing and cloud_configured() else self.cloud_toggle.grid_remove()
        if g.nozzle is None:
            self.nozzle.configure(text="吸嘴目标  — mm")
        else:
            x,y,z=g.nozzle
            self.nozzle.configure(text=f"吸嘴目标  X {x:.1f}  Y {y:.1f}  Z {z:.1f} mm")
        self.draw()

def install(namespace):
    # OpenCV's worker startup dominates the small Hough and warp operations here.
    cv2.setNumThreads(1)
    cls=namespace["DetecterWindow"]
    original_window,old_poll,old_close=cls.window,cls.poll_window,cls.close
    original_render=namespace["tk_show_img"]
    def window(self,root):
        original_window(self,root)
        self.live_epoch=0;self.board_job=None;self.board_reference=None
        self.discard_session=False
        self.confirmed_link=self.board_leaving=self.board_close_after=False
        self.board_feed=FrameFeed(self);self.game_message="";self.camera_label_now=""
        self.preview_points={};self.preview_states={};self.preview_count="";self.opening_hint="";self.opening_camera=False
        self.projection_points={}
        self.camera_calibration=None
        self.camera_calibration_status=self.camera_calibration_issue=""
        self.preview_epoch=0;self.auto_tried=set();self.model_requested=False
        self.live_board=BoardPanel(self);self.game_mode.set(2);self.detection_mode=2
        root.title("Verity Robot · 象棋对弈")
        root.minsize(730,470);root.geometry(f"{min(1140,root.winfo_screenwidth()-45)}x{min(690,root.winfo_screenheight()-90)}")
        self.live_board.show(True)
        self.board_finish_leave=lambda:finish_leave(self)
        self.render_chess_preview=lambda image:picture(self.panel,image, self.live_board.camera)
        self.live_board.refresh()
        root.after(80,lambda:boot(self))
    def boot(self):
        if self.closed:return
        if self.self_yolo is None and not self.model_requested:
            self.model_requested=True
            self.inp1.delete(0,"end");self.inp1.insert(0,"cpu")
            self.load_model()
    def reload_camera(self):
        if self.board_job:return
        self.game_message="";self.auto_tried.clear()
        if self.self_yolo is None:
            self.model_requested=False;boot(self)
        else:self.refresh_cameras()
    def pick_camera(self,label):
        if self.closed or self.board_job or self.opening_camera:return
        choice=getattr(self,"_camera_choices",{}).get(label)
        if choice is None:return
        self.camera_calibration=None
        self.camera_calibration_status=self.camera_calibration_issue=""
        self.preview_epoch+=1;self.detect_flag=False;self.chess_board_ready=False;self.preview_points={};self.preview_count=""
        self.preview_states={};self.opening_hint="";self.projection_points={}
        self.board_feed.invalidate();self.auto_tried.add(label);self.camera_label_now=label
        self.opening_camera=True;self.game_message=""
        self.cameraselect.set(label);self.open_camera(choice)
    def refresh(self):
        # The camera widget loader and the hand detector keep their original background jobs.
        result=old_poll(self)
        if self.closed:return result
        if self.opening_camera and (self.preview_running or str(self.refresh_camera.cget("state"))=="normal"):
            self.opening_camera=False
        choices=getattr(self,"_camera_choices",{})
        if self.self_yolo is not None and not self.capture and not self.opening_camera and not self.auto_tried and choices:
            real=[k for k,v in choices.items() if not v.virtual]
            best=next((k for k in real if "lrcp" in k.lower()),None)
            if best or len(real)==1:self.pick_camera(best or real[0])
        if self.preview_running and self.capture is not None and not self.detect_flag:
            self.preview_running=False;self.detect_flag=True
            epoch=self.preview_epoch
            def failed(message):
                if epoch==self.preview_epoch and not self.closed:
                    self.game_message=message;self.detect_flag=False;self.chess_board_ready=False
                    if self.board_job:self.disconnect_robot()
            self.background(lambda:camera_loop(self,epoch),None,failed)
        self.live_board.refresh()
        return result
    def camera_loop(self,epoch):
        from robot.game_board import Locator
        from robot.game_read import cells_from, shell_from_grid
        from robot.colour_read import ColourReader,stable_opening,colours,same_camera_pose
        standard=colours(cells_from(opening_positions(OPENING)))
        from robot.snapshot_vision import grid_point,transform_points
        locator=Locator();reader=ColourReader();arm=manual.ManualRobot()
        previous=reference=cached=None;last_scan=last_read=last_a4=0.;last_small=None;recent=[]
        pose = None
        projection_pose=None
        failure = []
        changed = threading.Event()
        stopped = threading.Event()
        preview = self.live_board
        latest = None
        store = A4CalibrationStore(manual.robot_master.ROOT)
        device = store.device_id(getattr(self,"_camera_key",None))
        pending = saved = verified_pose = None
        paper_seen = 0.
        try:
            saved = store.load(device)
        except (OSError, ValueError, TypeError, KeyError, cv2.error):
            if self.preview_epoch==epoch:
                self.camera_calibration_issue = "无法读取上次 A4 标定，请重新放入校准纸。"
        if saved is not None and self.preview_epoch==epoch:
            self.camera_calibration_issue = "正在核对上次 A4 标定与当前棋盘位置。"

        def running():
            return not (self.closed or stopped.is_set()) and self.detect_flag and self.preview_epoch==epoch

        def capture():
            nonlocal latest
            previous_frame = None
            try:
                while running():
                    raw = self.get_video_frame()
                    stamp = time.monotonic()
                    if not running():
                        return
                    if raw is previous_frame or (previous_frame is not None and np.array_equal(raw, previous_frame)):
                        time.sleep(.002)
                        continue
                    previous_frame = raw
                    latest = stamp, raw
                    preview_stamp = time.perf_counter()
                    preview.capture_stats.append(preview_stamp)
                    preview.last_timing = preview_stamp, raw
                    self.board_feed.put(raw, pose)
                    changed.set()
            except Exception as error:
                failure.append(error)
                changed.set()

        worker = threading.Thread(target=capture, name="xiangqi-camera", daemon=True)
        worker.start()
        last_frame = None
        try:
            while running():
                changed.wait(.1)
                changed.clear()
                if failure:
                    raise failure[0]
                packet = latest
                if packet is None or packet[1] is last_frame:
                    continue
                now,raw = packet
                last_frame = raw
                recent=(recent+[raw])[-3:]
                if (len(recent)==3 and now-last_a4>.6 and self.board_job is None
                        and preview.game.phase in PREVIEW_PHASES):
                    last_a4 = now
                    calibration = stable_a4_calibration(recent)
                    if calibration is not None and running() and self.board_job is None:
                        pending = calibration
                        paper_seen = now
                        self.camera_calibration_issue = "移开校准纸，让相机看清棋盘后保存标定。"
                        self.camera_calibration = None
                        self.camera_calibration_status = "A4 九点已识别"
                view = self.board_reference
                if view is not None:
                    pose = view.corners
                else:
                    small = cv2.resize(cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY),(48,36)).astype(np.float32)
                    if last_small is not None and np.abs(small-last_small).mean()>6:
                        cached=None;previous=None;last_scan=0;recent=[]
                    last_small=small
                    if len(recent)==3 and (self.board_job is None or cached is None) and now-last_scan>(4.0 if cached is not None else .16):
                        if previous is not None and reference is not None and same_camera_pose(reference,raw,previous):
                            cached=previous
                        else:
                            previous=stable_opening(recent,locator,reader,standard)
                            if previous is None:
                                candidate=shell_from_grid(raw,locator)
                                if candidate is not None and same_camera_pose(recent[0],raw,candidate):
                                    previous=candidate
                            reference=raw.copy() if previous is not None else None
                            cached=previous
                        last_scan=now
                    pose=cached
                if pose is None:
                    projection_pose=None
                    self.projection_points={}
                elif projection_pose is None or np.max(np.abs(pose-projection_pose))>.7:
                    self.projection_points=projected_grid(raw,pose)
                    projection_pose=pose.copy()
                if pose is not None and len(recent)==3 and not self.board_job and running():
                    if pending is not None and now-paper_seen>.9:
                        try:
                            pending.board_transform(SimpleNamespace(corners=pose,matrix=board_transform(pose)),
                                                    SimpleNamespace(raw=raw),arm)
                        except VisionUncertain as error:
                            self.camera_calibration_issue = str(error)
                        else:
                            pending.bind_board(pose,arm)
                            saved,self.camera_calibration = pending,pending
                            self.camera_calibration_issue = ""
                            self.camera_calibration_status = "A4 已标定"
                            if device is not None:
                                try:
                                    store.save(device,pending)
                                except OSError:
                                    self.game_message = "A4 标定当前可用，保存失败。"
                                else:
                                    self.camera_calibration_status = "A4 已保存"
                                    self.game_message = ""
                            verified_pose = pose
                            pending = None
                    elif pending is None and saved is not None and verified_pose is not pose:
                        try:
                            saved.verify_board(pose,raw.shape,arm)
                        except VisionUncertain as error:
                            self.camera_calibration_issue = str(error)
                            self.camera_calibration = None
                            self.camera_calibration_status = ""
                        else:
                            if self.camera_calibration is None:
                                self.camera_calibration_status = "A4 已恢复"
                            self.camera_calibration = saved
                            self.camera_calibration_issue = ""
                        verified_pose = pose
                self.chess_board_ready=pose is not None
                if (pose is not None and len(recent)==3 and preview.game.phase in PREVIEW_PHASES
                        and now-last_read>.65):
                    matrix=board_transform(pose)
                    mat=np.linalg.inv(matrix)
                    squares=[(x,y) for y in range(10) for x in range(9)]
                    pts=transform_points(mat,[grid_point(p) for p in squares])
                    observed=[reader.inspect(frame,pts[[0,8,89,81]]) for frame in recent]
                    vis=np.logical_and.reduce([v[2] for v in observed])
                    self.preview_points={p:(pt,arm.square_xyz(p),False) for p,pt in zip(squares,pts)}
                    flat=rectify(raw,matrix)
                    expected=colours(cells_from(preview.game.cells)) if preview.game.confirmed else standard
                    states,certain=board_evidence(observed,flat,expected)
                    self.preview_states=dict(zip(squares,map(int,np.where(certain,states,3))))
                    self.preview_count=f"红 {sum(states==1)} · 黑 {sum(states==2)}" if vis.all() else "棋盘边缘未入镜"
                    different=[coord(squares[j]) for j in np.flatnonzero(certain & (states!=standard))]
                    self.opening_hint=("开局待核对格位 "+"、".join(different[:8]) if different else "")
                    last_read=now
                elif pose is None and preview.game.phase in PREVIEW_PHASES:
                    self.preview_points={};self.preview_states={};self.preview_count="";self.opening_hint=""
        finally:
            stopped.set()
            worker.join(timeout=3.1)
            arm.close()
    def connect(self,mode):
        if mode!=2 or self.board_job or self.connect_flag:return False
        link=manual.ManualRobot()
        try:
            if link.connect_robot()!=0:return False
            link.client.settimeout(3)
            link.send_line("chess ready")
            reply = link.responses.readline(4096).decode("utf-8").strip()
            if reply != "done":
                return reply.removeprefix("error:").strip() or "机械臂连接已关闭。"
        except (OSError, ValueError):
            return "无法确认吸嘴起点，请检查机械臂控制窗口。"
        finally:link.close()
        self.game_message="";self.live_epoch+=1;self.confirmed_link=self.connect_flag=True
        self.robot_master=None;return True
    def finish_leave(self):
        self.live_epoch+=1;self.board_leaving=self.confirmed_link=self.connect_flag=False
        self.board_reference=None;self.board_feed.invalidate();self.live_board.game=LiveGame()
        self.game_message=""
        if self.discard_session:
            self.discard_session=False
            try:
                self.live_board.transfer_settings.abandon()
            except OSError as error:
                self.game_message=f"结束对弈后无法归档上局记录：{error}"
    def leave(self,end_game=False):
        self.discard_session=self.discard_session or end_game
        if self.board_job:
            self.board_leaving=True;self.board_job[0].set();self.board_job[1].set()
            self.live_board.game.phase="stopping"
            self.live_board.game.nozzle=None
        else:finish_leave(self)
    def close(self):
        if self.board_job:
            self.board_close_after=True;leave(self);return
        finish_leave(self);return old_close(self)
    def picture(panel,image,target=None):
        if target is None:
            target=getattr(panel,"_board_view",None)
        if target is None:return original_render(panel,image)
        if image is None:return
        from PIL import Image,ImageTk
        h,w=image.shape[:2];ratio=min(max(1,target.winfo_width())/w,max(1,target.winfo_height())/h)
        frame=cv2.resize(image,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
        owner=target._game_owner;g=owner.live_board.game
        board = owner.live_board
        grid={p:tuple(round(float(v)*ratio) for v in pixel)
              for p,pixel in owner.projection_points.items()}
        if len(grid)==90:
            for row in range(10):
                cv2.line(frame,grid[0,row],grid[8,row],(98,144,112),1,cv2.LINE_AA)
            for col in range(9):
                cv2.line(frame,grid[col,0],grid[col,4],(98,144,112),1,cv2.LINE_AA)
                cv2.line(frame,grid[col,5],grid[col,9],(98,144,112),1,cv2.LINE_AA)
                if col in (0,8):
                    cv2.line(frame,grid[col,4],grid[col,5],(98,144,112),1,cv2.LINE_AA)
        coordinates=owner.preview_points if g.phase in PREVIEW_PHASES else g.coordinates
        for p,(pixel,xyz,measured) in coordinates.items():
            if not measured and p!=g.selected:
                continue
            point=tuple(round(float(v)*ratio) for v in pixel)
            cv2.circle(frame,point,6 if p==g.selected else 3,(220,235,55),1,cv2.LINE_AA)
            if p==g.selected and p in board.display_cells:
                label=f"{coord(p)} ({xyz[0]:.1f},{xyz[1]:.1f}) mm"
                cv2.putText(frame,label,(point[0]+6,point[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.40,(220,235,55),1,cv2.LINE_AA)
        mark=g.black_move or g.red_move
        if mark and mark[0] in grid and mark[1] in grid:
            cv2.arrowedLine(frame,grid[mark[0]],grid[mark[1]],(45,240,235),2,cv2.LINE_AA,tipLength=.18)
        ph=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),master=target)
        target.configure(image=ph,text="");target.pyimage1=ph
        stamp = time.perf_counter()
        board.last_image = image
        packet = board.last_timing
        if packet and packet[1] is image:
            board.display_stats.append((stamp,1000*(stamp-packet[0])))
    cls.window=window;cls.poll_window=refresh;cls.connect_robot=connect;cls.disconnect_robot=leave;cls.close=close
    cls.pick_camera=pick_camera;cls.reload_camera=reload_camera
    namespace["tk_show_img"]=picture

