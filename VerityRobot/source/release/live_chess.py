"""Display the confirmed Xiangqi position in the original detection window."""
from collections import deque
import json
import threading
import time
import cv2
import tkinter as tk
from tkinter import ttk
import numpy as np
from robot import chess, manual_chess as manual
from robot.fixed_turns import FrameFeed
from robot.board_mapping import (
    DEFAULT_DIMENSIONS, BoardMappingStore, calibration_key, logical_corners, same_pose, validation_key,
)
from robot.full_game import (
    ConfirmedSession, InstructionSession, board_evidence, grid_matches, inspect_piece_types, locate_board, piece_center,
    recognition_frame, refine_grid_corners,
)
from robot.chess_transfer import Settings
from robot.game_speech import GameSpeech
from robot.pickup_height import PickupHeight
from robot.position_setup import configured as cloud_configured
from robot.manual_chess import PIECES, square_name
from robot.vision_chess import legal_plays, opening_positions
from robot.snapshot_vision import SQUARES, VisionUncertain, board_transform, rectify

OPENING = chess.Position(chess.initial,0)
SHEET = "#fcf5e6"
INK = "#2e302b"
RED = "#a02c28"
GREEN = "#007266"


def arm_reply(arm, message):
    arm.send_line(wire_command(message))
    reply = arm.responses.readline(4096).decode("utf-8").strip()
    if reply != "done":
        raise RuntimeError(reply.removeprefix("error:").strip() or "机械臂连接已关闭。")


def coord(point):
    return square_name(point).upper()


def move_text(piece, source, target):
    return ("红" if piece.isupper() else "黑") + PIECES[piece] + "  " + coord(source) + " → " + coord(target)


PREVIEW_PHASES = ("opening", "starting", "paused", "error", "instruction")
INSTRUCTION_SQUARES = {coord(p):p for p in SQUARES}


def preview_layout(states, reference, plays, identified=None):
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
    identified = identified or {}
    return {
        point: identified[point] if point in identified and expected(identified[point]) == side
        else reference[point] if point in reference and expected(reference[point]) == side
        else "+" if side == 1 else "-"
        for point,side in visible.items()
    }


def preview_piece_types(reader, frames, corners, layout):
    from robot.game_board import LETTERS
    focus = {y * 9 + x: piece for (x, y), piece in layout.items() if piece in ("+", "-")}
    if not focus:
        return {}
    votes = [inspect_piece_types(reader, frame, corners, focus) for frame in frames]
    result = {}
    for i, token in focus.items():
        glyphs = [LETTERS[row["cells"][i]] for row in votes
                  if row.get("cells") is not None
                  and i not in row.get("unknown", ()) and i not in row.get("uncertain", ())
                  and row["point_confidence"][i] >= .78]
        if len(glyphs) == len(frames) and len(set(glyphs)) == 1:
            glyph = glyphs[0]
            if glyph != "." and glyph.isupper() == (token == "+"):
                result[i % 9, i // 9] = glyph
    return result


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
            self.phase,self.retry,self.retry_waiting = "paused",None,False
            self.nozzle = None
        elif kind == "relocating":
            self.phase,self.hint,self.retry,self.retry_waiting = "relocating",data,None,False
            self.coordinates = {}
            self.nozzle = None
        elif kind == "notice":
            self.hint, action = data
            if self.phase == "paused" and self.retry_waiting and action is None:
                return
            self.retry_waiting = False
            self.retry = action
            if action == "retry" and self.phase in ("black","verify","relocating","red"):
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
        if self.phase == "instruction":
            return "正在执行移棋", self.hint
        if self.phase == "instruction_stopping":
            return "正在停止移棋", ""
        if self.phase == "opening":
            if not located:
                return "等待棋盘入镜", "请让棋盘四角完整入镜。"
            return "准备开局", ""
        human = "黑方" if self.human_black else "红方"
        machine = "红方" if self.human_black else "黑方"
        titles = {
            "starting":"识别棋局", "setup":"核对当前局面", "red":f"轮到{human}", "think":f"{machine}思考中",
            "black":f"{machine}走棋中", "verify":f"核对{machine}落点", "paused":"机械臂已暂停",
            "relocating":"棋盘重新定位", "error":"对弈暂停", "end":"对局结束", "stopping":"正在结束对弈",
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



from robot.operation_log import Task, attach as attach_log, event as audit, interaction, wire_command
from uuid import uuid4

class BoardPanel:
    def __init__(self, owner):
        self.owner = owner
        self.game = LiveGame()
        self.visible = False
        self.key = None
        self.display_cells = {}
        root = owner.root
        attach_log(root)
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
        self.camera_retry = ttk.Button(bar, text="重新连接", command=owner.reload_camera)
        ttk.Button(bar,text="刷新版本",
                   command=lambda: root._root().event_generate("<<VerityRefreshVersion>>")).pack(side="right")
        self.camera_retry.pack(side="left")
        mapping_bar = ttk.Frame(left)
        mapping_bar.grid(row=2,column=0,sticky="ew",pady=(5,0))
        self.show_grid = tk.BooleanVar(master=mapping_bar, value=True)
        ttk.Checkbutton(mapping_bar, text="显示格号", variable=self.show_grid).pack(side="left",padx=7)
        self.mapping_status = ttk.Label(mapping_bar)
        self.mapping_status.pack(side="left")
        self.capture_stats = deque(maxlen=300)
        self.display_stats = deque(maxlen=300)
        self.last_image = None
        self.last_timing = None
        self.connecting = False
        self.animation = None
        self.animation_pending = False
        self.camera = tk.Label(left, bg="#191b1b", bd=0,text="等待相机画面",fg="#d9dfdb")
        self.camera.grid(row=1, column=0, sticky="nsew");self.camera._game_owner=owner
        self.camera.bind("<Button-1>",self.click_camera)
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
        self.canvas.bind("<Button-3>", lambda event:self.click(event,edit=True))
        self.canvas.bind("<Escape>", lambda e: self.choose(None))
        self.canvas.bind("<Key>", self.key_select)
        self.cursor = (4,3)
        self.hint = ttk.Label(side, justify="left", wraplength=300)
        self.hint.grid(row=3, column=0, sticky="ew")
        self.detail = ttk.Label(side, justify="left", foreground="#384b4a")
        self.detail.grid(row=4, column=0, sticky="w")
        game_actions = ttk.Frame(side)
        game_actions.grid(row=5,column=0,sticky="ew",pady=(4,0))
        game_actions.columnconfigure(2,weight=1)
        self.button = ttk.Button(game_actions,text="开始对局",command=self.action)
        self.button.grid(row=0,column=0,sticky="w")
        self.button.grid_remove()
        self.instruction_running = False
        self.stop=ttk.Button(game_actions,text="结束对局",
                             command=lambda:owner.disconnect_robot(end_game=not self.instruction_running))
        self.stop.grid(row=0,column=1,sticky="w",padx=(8,0));self.stop.grid_remove()
        self.role=ttk.Combobox(game_actions,values=("我执红","我执黑"),state="readonly",width=9)
        self.role.current(0)
        self.role.grid(row=0,column=2,sticky="e")
        self.position_turn=ttk.Combobox(side,values=("红方走","黑方走"),state="readonly",width=9)
        self.position_turn.grid(row=6,column=0,sticky="w")
        self.position_turn.grid_remove()
        self.cloud=tk.BooleanVar(master=side,value=False)
        self.cloud_toggle=ttk.Checkbutton(side,text="腾讯云复核棋子",variable=self.cloud)
        self.cloud_toggle.grid(row=6,column=0,sticky="w")
        self.cloud_toggle.grid_remove()
        self.nozzle=ttk.Label(side, text="吸嘴目标  — mm",foreground="#384b4a")
        self.nozzle.grid(row=7,column=0,sticky="w",pady=(4,0))
        instruction = ttk.LabelFrame(side,text="指令移棋",padding=(6,4))
        instruction.grid(row=8,column=0,sticky="ew",pady=(5,0))
        self.instruction_fields = []
        for column,label in enumerate(("起点","目标格")):
            ttk.Label(instruction,text=label).grid(row=0,column=2*column,sticky="w")
            value = tk.StringVar(master=instruction)
            field = ttk.Combobox(instruction,values=tuple(INSTRUCTION_SQUARES),textvariable=value,width=4)
            field.grid(row=0,column=2*column+1,padx=(3,7))
            self.instruction_fields.append((field,value))
        self.instruction_button = ttk.Button(instruction,text="执行移棋",command=self.send_instruction)
        self.instruction_button.grid(row=0,column=4,sticky="w")
        self.point_window = None
        self.motion_revision = 0
        self.instruction_feedback = ttk.Label(instruction)
        self.instruction_feedback.grid(row=1,column=0,columnspan=5,sticky="w")
        for _,value in self.instruction_fields:
            value.trace_add("write",lambda *_:self.refresh())
        self.last_setup = None
        self.pickup_height = PickupHeight(manual.robot_master.ROOT)
        self.transfer_settings = Settings(manual.robot_master.ROOT)
        side.bind("<Configure>", lambda e:self.hint.configure(wraplength=max(100,e.width-24)))
        self.stage.bind("<Configure>", self.fit)
        self.camera.after(16, self.render_latest)

    def mapping_issue(self):
        w = self.owner
        if w.board_config_busy:
            return "正在后台校验 90 个棋盘点位。"
        if w.board_mapping_error:
            return w.board_mapping_error
        try:
            issue = w.board_store.issue(w.board_mapping)
        except (OSError, ValueError) as error:
            return str(error)
        if not issue and w.board_mapping.camera != repr(getattr(w, "_camera_key", None)):
            return "相机已切换，请使用原相机或重新定位棋盘。"
        if not issue and not w.mapping_pose_ok:
            return "已加载 90 个点位，等待相机核对棋盘位置。"
        return issue or w.board_load_error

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

    def click(self, event, *, edit=False):
        self.canvas.focus_set()
        x,y,step = self.geometry()
        p = round((event.x-x)/step),round((event.y-y)/step)
        self.choose(p,edit=edit)

    def click_camera(self, event):
        grid = getattr(self.camera,"_point_pixels",{})
        if len(grid) != 90:
            return
        x, y = event.x,event.y
        nearest = min(grid,key=lambda p:(x-grid[p][0])**2+(y-grid[p][1])**2)
        px,py = grid[nearest]
        spacing = min(np.hypot(*(np.subtract(grid[p],grid[q])))
                      for p,q in (((0,0),(1,0)),((0,0),(0,1))) if p in grid and q in grid)
        self.choose(nearest if np.hypot(x-px,y-py)<=spacing*.48 else None)

    def key_select(self, event):
        dxdy = {"Left":(-1,0),"Right":(1,0),"Up":(0,-1),"Down":(0,1)}
        if event.keysym in dxdy:
            x,y = self.cursor
            dx,dy = dxdy[event.keysym]
            self.cursor = min(8,max(0,x+dx)),min(9,max(0,y+dy))
            self.draw()
        elif event.keysym in ("Return","space"):
            self.choose(self.cursor)

    def choose(self, point, *, edit=False):
        g = self.game
        valid = point is not None and 0<=point[0]<9 and 0<=point[1]<10
        g.selected = point if valid else None
        if valid:
            audit("ui_board_square", status="SELECTED", square=coord(point), edit=edit)
        self.key = None
        self.refresh()
        if not edit or not valid or g.phase not in ("opening","setup") or not self.owner.chess_board_ready:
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

    def instruction_squares(self):
        names = [value.get().strip().upper() for _,value in self.instruction_fields]
        if all(name in INSTRUCTION_SQUARES for name in names) and names[0]!=names[1]:
            return tuple(INSTRUCTION_SQUARES[name] for name in names)
        return None

    def send_instruction(self):
        if self.owner.board_job is not None:
            return
        squares = self.instruction_squares()
        if squares is not None:
            self.action(instruction=squares)

    def open_point_retest(self):
        w = self.owner
        if self.point_window is not None and self.point_window.winfo_exists():
            self.point_window.lift()
            return
        board = w.board_mapping
        if w.board_job or self.mapping_issue() or not w.chess_board_ready:
            return
        popup = self.point_window = tk.Toplevel(w.root)
        popup.title("逐格复测与补偿")
        popup.transient(w.root)
        body = ttk.Frame(popup,padding=12)
        body.grid(sticky="nsew")
        selected = tk.StringVar(master=popup,value=coord(self.game.selected or (1,7)))
        dx, dy = [tk.StringVar(master=popup,value="0") for _ in range(2)]
        current = tk.StringVar(master=popup)
        candidate_text = tk.StringVar(master=popup)
        status = tk.StringVar(master=popup)
        pending = False
        verified = None
        records = []
        ttk.Label(body,text="棋格").grid(row=0,column=0,sticky="w")
        selector = ttk.Combobox(body,textvariable=selected,values=tuple(INSTRUCTION_SQUARES),
                                width=5,state="readonly")
        selector.grid(row=0,column=1,sticky="w")
        ttk.Label(body,textvariable=current).grid(row=1,column=0,columnspan=3,sticky="w",pady=(6,0))
        ttk.Label(body,text="补偿量 = 棋格实测坐标 − 吸嘴实测坐标（mm）").grid(
            row=2,column=0,columnspan=3,sticky="w",pady=(6,0))
        ttk.Label(body,text="ΔX / ΔY").grid(row=3,column=0,sticky="w")
        entries = [ttk.Entry(body,textvariable=value,width=9) for value in (dx,dy)]
        for column,entry in enumerate(entries,1):
            entry.grid(row=3,column=column,sticky="w",padx=(0,6))
        ttk.Label(body,textvariable=candidate_text).grid(row=4,column=0,columnspan=3,sticky="w",pady=(4,0))
        ttk.Label(body,text="移开选中格上的棋子。吸嘴会停在取放高度上方至少 5 mm。").grid(
            row=5,column=0,columnspan=3,sticky="w",pady=(6,0))
        ttk.Label(body,textvariable=status,wraplength=405).grid(row=7,column=0,columnspan=3,sticky="w",pady=(6,0))
        history = ttk.LabelFrame(body,text="补偿历史",padding=8)
        history.grid(row=8,column=0,columnspan=3,sticky="ew",pady=(10,0))
        history.columnconfigure(0,weight=1)
        active_label = ttk.Label(history,wraplength=420)
        active_label.grid(row=0,column=0,columnspan=2,sticky="w")
        history_choice = ttk.Combobox(history,width=35,state="readonly")
        history_choice.grid(row=1,column=0,sticky="ew",padx=(0,6),pady=(4,0))
        version_name = ttk.Entry(history,width=35)
        version_name.grid(row=3,column=0,sticky="ew",padx=(0,6),pady=(4,0))
        ttk.Label(history,text="版本名称").grid(row=2,column=0,sticky="w",pady=(6,0))

        def update_history_buttons(_event=None):
            index = history_choice.current()
            history_choice.configure(state="readonly" if records and not pending else "disabled")
            version_name.configure(state="disabled" if pending else "normal")
            archive_button.configure(state="disabled" if pending else "normal")
            load_button.configure(state="normal" if not pending and index >= 0
                                  and records[index].basis == board.compensation_basis()
                                  and not records[index].matches(board) else "disabled")
            history_hint.configure(text="该历史版本对应不同的棋盘位置、校准或取放高度。"
                                   if index >= 0 and records[index].basis != board.compensation_basis() else "")

        def refresh_history():
            nonlocal records
            try:
                records = w.board_store.compensation_versions()
            except OSError as error:
                records = []
                status.set(f"无法读取补偿历史。{error}")
            active = next((i for i, record in enumerate(records) if record.matches(board)), None)
            active_label.configure(text=f"当前生效　{records[active].label()}" if active is not None
                                   else f"当前补偿 {len(board.adjustments)} 格 · 未存为版本")
            history_choice.configure(values=[f"{record.label()} · {len(record.adjustments)} 格" for record in records])
            if records:
                history_choice.current(active if active is not None else 0)
            else:
                history_choice.set("暂无补偿历史")
            update_history_buttons()

        def archive():
            if pending or w.board_mapping is not board or w.board_job or self.mapping_issue():
                status.set("棋盘状态已变化，请重新打开逐格复测。")
                return
            try:
                record = w.board_store.archive_compensation(board,version_name.get())
            except (OSError, ValueError) as error:
                status.set(str(error))
                return
            version_name.delete(0,"end")
            refresh_history()
            status.set(f"已保存「{record.name}」，共 {len(record.adjustments)} 格。")

        def use_version():
            index = history_choice.current()
            if index < 0 or pending or w.board_mapping is not board or w.board_job or self.mapping_issue():
                return
            record = records[index]
            try:
                candidate = record.apply_to(board)
                if not any(entry.matches(board) for entry in records):
                    w.board_store.archive_compensation(board,"切换前备份")
            except (OSError, ValueError, TypeError) as error:
                status.set(str(error))
                return
            set_pending(True)
            status.set(f"正在校验「{record.name}」的取放路径。")
            w.validate_point_adjustment(board,candidate,lambda error:finish_change(
                error,f"已应用「{record.name}」，共 {len(record.adjustments)} 格。"))

        load_button = ttk.Button(history,text="应用所选版本",command=use_version)
        load_button.grid(row=1,column=1,sticky="ew",pady=(4,0))
        archive_button = ttk.Button(history,text="保存为补偿版本",command=archive)
        archive_button.grid(row=3,column=1,sticky="ew",pady=(4,0))
        history_hint = ttk.Label(history,wraplength=420)
        history_hint.grid(row=4,column=0,columnspan=2,sticky="w")
        history_choice.bind("<<ComboboxSelected>>",update_history_buttons)

        def proposal():
            square = INSTRUCTION_SQUARES[selected.get()]
            x,y = board.xy[square]
            return square, (x+float(dx.get()),y+float(dy.get()))

        def update(*_):
            point = INSTRUCTION_SQUARES[selected.get()]
            x,y = board.xy[point]
            offset_x,offset_y = next(((u,v) for c,r,u,v in board.adjustments if (c,r)==point),(0.,0.))
            current.set(f"当前指令  X {x:.3f}   Y {y:.3f} mm\n"
                        f"已保存补偿  ΔX {offset_x:+.3f}   ΔY {offset_y:+.3f} mm")
            try:
                square,xy = proposal()
                candidate = board.adjust(square,*xy)
                candidate_text.set(f"候选指令  X {xy[0]:.3f}   Y {xy[1]:.3f} mm")
            except ValueError:
                candidate = None
                candidate_text.set("请输入有效补偿量，沿棋盘横纵方向各小于一格。")
            retest_button.configure(state="normal" if candidate is not None and not pending else "disabled")
            save_button.configure(state="normal" if candidate is not None and not pending
                                  and verified == (square,xy,self.motion_revision)
                                  and candidate.xy != board.xy else "disabled")

        def set_pending(value):
            nonlocal pending
            pending = value
            selector.configure(state="disabled" if value else "readonly")
            for entry in entries:
                entry.configure(state="disabled" if value else "normal")
            update_history_buttons()
            update()

        def retest():
            nonlocal verified,board
            latest=w.board_mapping
            if latest is not None and latest is not board and latest.identity()==board.identity():
                board=latest
            if w.board_mapping is not board or w.board_job or self.mapping_issue():
                status.set("当前点位不可复测，请核对棋盘，关闭窗口后重试。")
                return
            square,xy = proposal()
            verified = None
            set_pending(True)
            status.set(f"正在核对 {coord(square)} 并准备悬停。")

            def finished(error):
                nonlocal verified
                if not popup.winfo_exists():
                    return
                verified = None if error else (square,xy,self.motion_revision)
                status.set(error or f"已到达 {coord(square)} 上方。请确认吸嘴对准交点，再保存该格。")
                set_pending(False)

            self.action(retest=(square,xy,finished))

        def finish_change(error, message):
            nonlocal board, verified
            if not popup.winfo_exists():
                return
            if not error:
                board = w.board_mapping
                verified = None
                w.game_message = message
                dx.set("0")
                dy.set("0")
                self.refresh()
            set_pending(False)
            refresh_history()
            status.set(error or message)

        def save():
            square,xy = proposal()
            if (verified != (square,xy,self.motion_revision) or w.board_mapping is not board or w.board_job
                    or self.mapping_issue()):
                status.set("点位状态已变化，请关闭窗口并重新复测。")
                return
            set_pending(True)
            status.set(f"正在校验 {coord(square)} 的补偿和取放路径。")

            w.validate_point_adjustment(board,board.adjust(square,*xy),lambda error:finish_change(
                error,f"{coord(square)} 补偿已保存。可用「指令移棋」验证该格取棋和落子。"))

        retest_button = ttk.Button(body,text="悬停复测",command=retest)
        retest_button.grid(row=6,column=0,sticky="w",pady=(8,0))
        save_button = ttk.Button(body,text="确认对准并保存该格",command=save)
        save_button.grid(row=6,column=1,columnspan=2,sticky="w",pady=(8,0))
        def change_square(*_):
            nonlocal verified
            verified = None
            dx.set("0")
            dy.set("0")
            status.set("")
            update()
        selected.trace_add("write",change_square)
        for field in (dx,dy):
            field.trace_add("write",update)
        popup.protocol("WM_DELETE_WINDOW",lambda: None if pending else popup.destroy())
        update()
        refresh_history()

    def action(self, start_position=None, *, instruction=None, retest=None, _user=None):
        w,g = self.owner,self.game
        user = _user or interaction.get()
        hover_id=uuid4().hex if retest is not None else None
        def trace(stage,**extra):
            if hover_id:
                audit(stage,task_id=hover_id,square=coord(retest[0]),xyz=retest[1],
                      phase=self.game.phase,job_active=w.board_job is not None,
                      board_ready=w.chess_board_ready,config_busy=w.board_config_busy,
                      connected=w.connect_flag,**extra)
        trace("hover_requested")
        single = instruction is not None or retest is not None
        if (w.board_config_busy or (single and w.board_job)
                or (not w.board_job and self.mapping_issue())):
            if retest is not None:
                trace("hover_denied",reason="当前无法复测，请先核对棋盘点位。")
                retest[2]("当前无法复测，请先核对棋盘点位。")
            self.refresh()
            return
        if not w.connect_flag:
            if not w.chess_board_ready or self.connecting:
                if retest is not None:
                    trace("hover_denied",reason="请等待棋盘入镜和控制器连接完成再复测。")
                    retest[2]("请等待棋盘入镜和控制器连接完成再复测。")
                return
            self.connecting = True
            w.game_message = "正在检查机械臂连接。"
            def linked(ok):
                self.connecting = False
                if w.closed:
                    return
                if ok is True:
                    w.game_message = ""
                    self.action(start_position,instruction=instruction,retest=retest,_user=user)
                else:
                    w.game_message = ok if isinstance(ok,str) else "请先在机械臂控制窗口连接设备并开启「下棋&抓取」。"
                    if retest is not None:
                        retest[2](w.game_message)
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
            audit("game_resume_requested", task_id=getattr(w, "_audit_active_task", None) or getattr(w, "_audit_game_task", None), status="RECOVERING")
            w.board_job[1].set()
            self.refresh()
            return
        if w.board_job is not None or g.phase not in ("opening","error","end") or not w.chess_board_ready:
            if retest is not None:
                trace("hover_denied",reason="请等待棋盘入镜并结束当前操作后再复测。")
                retest[2]("请等待棋盘入镜并结束当前操作后再复测。")
            return
        if start_position is None:
            try:
                pending = not single and self.transfer_settings.pending() is not None
            except (OSError, ValueError) as error:
                self.game.event("error",f"无法读取原对局记录：{error}")
                self.refresh()
                return
            if not pending:
                start_position=(None,self.cloud.get(),self.role.get()=="我执黑",g.opening_edits.copy())
        epoch = w.live_epoch
        self.motion_revision += 1
        self.game = g = LiveGame()
        self.last_setup = None
        g.human_black=bool(start_position and len(start_position)>2 and start_position[2])
        self.instruction_running = single
        g.phase = "instruction" if self.instruction_running else "starting"
        g.hint = ("{} → {}，正在核对盘面。".format(*map(coord,instruction))
                  if instruction is not None else f"正在复测 {coord(retest[0])}。"
                  if retest is not None else "请保持盘面静止并移开手。")
        w.game_message = ""
        cancelled, recheck = threading.Event(),threading.Event()
        w.board_job = cancelled,recheck
        kind = "悬停复测" if retest is not None else "手动搬运" if instruction is not None else "对局"
        task = Task(kind, task_id=hover_id, parent_event_id=user,
                    **(dict(start=coord(instruction[0]), target=coord(instruction[1])) if instruction else {}))
        w._audit_game_task = task.id
        w._audit_active_task = None
        task.state("QUEUED")
        w.position_draft = None
        last_lift = [object()]
        previous_speech = getattr(self, "game_speech", None)
        if previous_speech is not None:
            previous_speech.stop()
        speech = None if single else GameSpeech(cancelled)
        self.game_speech = speech

        def emit(kind, data):
            if kind == "speech":
                if speech is not None:
                    speech.say(data)
                return
            if kind == "recovering" and speech is not None:
                speech.say("正在核对棋盘，请稍候。")
            if kind in ("sides","end","verify","error","ready","scanning","step","coordinates"):
                audit("game_" + kind, source="VISION" if kind in ("verify","coordinates","scanning") else "SYSTEM",
                      status="FAILED" if kind == "error" else None,
                      data=data)
            if kind=="lift":
                if last_lift[0]==data:
                    return
                last_lift[0]=data
            def deliver(_):
                if w.live_epoch==epoch and not w.closed and not cancelled.is_set():
                    if single:
                        if kind in ("coordinates","nozzle"):
                            self.game.event(kind,data)
                        elif kind=="step":
                            self.game.hint = data[0]
                        elif kind=="verify":
                            self.game.hint = "正在核对落点。"
                        return
                    old_cells = self.game.cells.copy()
                    self.game.event(kind,data)
                    if kind=="setup":
                        self.position_turn.current(1 if self.game.setup_black else 0)
                    next_cells = self.game.cells
                    self.animate(old_cells, next_cells)
            w.events.put((deliver,None))

        def run():
            with task.activate():
                task.state("RUNNING")
                message = run_session()
                task.state("CANCELLED" if cancelled.is_set() else "FAILED" if message else "SUCCEEDED",
                           error=message or None)
                return message

        def run_session():
            try:
                if retest is not None:
                    session=InstructionSession(w,cancelled,recheck,emit)
                    session.check_point_revision=retest[3] if len(retest)>3 else None
                    session.retest(*retest[:2],task_id=hover_id)
                elif instruction is not None:
                    InstructionSession(w,cancelled,recheck,emit).run(*instruction)
                else:
                    ConfirmedSession(w,cancelled,recheck,emit,start_position).run()
                return ""
            except Exception as error:
                if speech is not None:
                    speech.say("对弈暂停，请查看屏幕提示。")
                return str(error)
            finally:
                if speech is not None:
                    speech.finish()

        def finished(message):
            if w.board_job is None or w.board_job[0] is not cancelled:
                return
            w.board_job = None
            self.instruction_running = False
            if w.board_close_after:
                w.close()
            elif w.board_leaving:
                w.board_finish_leave()
            elif w.live_epoch==epoch and not w.closed:
                if retest is not None:
                    self.game = LiveGame()
                    self.refresh()
                    trace("hover_finished",cancelled=cancelled.is_set(),error=message)
                    retest[2]("已停止复测。" if cancelled.is_set() else message)
                elif instruction is not None:
                    self.game = LiveGame()
                    w.game_message = (f"移棋未完成。{message}" if message
                                      else "移棋完成。{} → {}".format(*map(coord,instruction)))
                elif message:
                    self.game.event("error",message)
        w.background(run,finished,finished)
        self.refresh()

    def refresh(self):
        w,g=self.owner,self.game
        pending_game = w.board_job is None and self.transfer_settings.journal.is_file()
        choosing = w.board_job is None and not pending_game
        for widget in w.root.grid_slaves():
            if widget is not self.stage:widget.grid_remove()
        choices=tuple(getattr(w,"_camera_choices",{}))
        if tuple(self.selector.cget("values"))!=choices:self.selector.configure(values=choices)
        selected = w.camera_label_now if w.camera_label_now in choices else ""
        if self.selector.get() != selected:
            self.selector.set(selected)
        camera_busy = w.board_job or w.board_config_busy or w.opening_camera or str(w.refresh_camera.cget("state")) == "disabled"
        self.selector.configure(state="disabled" if camera_busy else "readonly")
        self.camera_retry.configure(state="disabled" if camera_busy else "normal",
                                    text="重新连接" if w.camera_label_now else "刷新相机")
        head,hint=g.summary(w.chess_board_ready)
        mapping_issue = self.mapping_issue() if not w.board_job else ""
        locked = w.board_mapping is not None and w.mapping_pose_ok and not mapping_issue and g.phase != "relocating"
        self.mapping_status.configure(text="90 个点位已锁定" if locked else "")
        if mapping_issue and w.detect_flag:hint=mapping_issue
        elif w.game_message:hint=w.game_message
        elif pending_game and g.phase == "opening":
            hint = "有一局待恢复。可继续原对局，或结束原对局后重新开局。"
        elif g.phase == "opening" and not w.detect_flag:
            camera_status = w.status.get()
            if any(word in camera_status for word in ("无法", "失败", "断开")):
                hint = camera_status
        elif g.phase == "opening" and w.opening_hint.startswith("开局待核对"):
            hint = w.opening_hint + "。点击棋格可纠正。"
        actions = {"retry":"继续对弈","resume":"继续对弈","confirm_setup":"确认局面"}
        text="正在复核…" if g.retry and g.retry_waiting else actions.get(
            g.retry,"继续对弈" if pending_game else "开始对局")
        enabled=bool((g.retry and not g.setup_missing and not g.retry_waiting) or
                     (w.board_job is None and w.chess_board_ready and not self.connecting and not w.board_config_busy and not mapping_issue))
        can_edit_instruction = w.board_job is None and not self.connecting
        for field,_ in self.instruction_fields:
            field.configure(state="normal" if can_edit_instruction else "disabled")
        selection = self.instruction_squares()
        self.instruction_button.configure(state="normal" if enabled and can_edit_instruction and selection else "disabled")
        if any(value.get().strip() for _,value in self.instruction_fields) and not selection:
            self.instruction_feedback.configure(text="请输入两个不同的格号，如 H7、G7。")
            self.instruction_feedback.grid()
        else:
            self.instruction_feedback.grid_remove()
        selected=g.selected if g.selected is not None else g.lift
        is_preview = g.phase in PREVIEW_PHASES
        positions=w.preview_points if is_preview else (g.coordinates or w.preview_points)
        if is_preview:
            legal = g.legal if g.confirmed else legal_plays(OPENING)
            self.display_cells = preview_layout(w.preview_states, g.cells, legal, w.preview_types)
            if g.phase == "opening":
                for point,kind in g.opening_edits.items():
                    if kind is None:
                        self.display_cells.pop(point,None)
                    else:
                        self.display_cells[point] = kind
                if g.opening_edits and not pending_game and not w.game_message and not mapping_issue:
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
            detail=f"{coord(selected)}　{what}　{'棋心' if measured else '交点'} ({pt[0]:.0f}, {pt[1]:.0f}) px"
            if xyz is not None:
                point_kind = "交点待校验" if is_preview and not locked else "机械臂交点"
                detail += f"｜{point_kind} X {xyz[0]:.1f}  Y {xyz[1]:.1f}  Z {xyz[2]:.1f} mm"
        else:
            detail = ""
        move = g.move_line()
        visible=bool(g.retry or (w.board_job is None and w.chess_board_ready))
        stop_visible = bool(w.board_job) or pending_game
        stop_text = "停止动作" if self.instruction_running else "结束对局"
        key=(head,hint,text,enabled,visible,choosing,stop_visible,stop_text,detail,move,
             g.phase,tuple(sorted(self.display_cells.items())),g.red_move,g.black_move,selected,g.turns,g.nozzle)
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
        self.stop.grid() if stop_visible else self.stop.grid_remove()
        self.stop.configure(text=stop_text)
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
    if cls.__dict__.get("_live_chess_installed"):
        return
    original_window,old_poll,old_close=cls.window,cls.poll_window,cls.close
    original_render=namespace["tk_show_img"]
    def window(self,root):
        original_window(self,root)
        root._verity_detector = self
        self.live_epoch=0;self.board_job=None;self.board_reference=None
        self.discard_session=False
        self.confirmed_link=self.board_leaving=self.board_close_after=False
        self.board_feed=FrameFeed(self);self.game_message="";self.camera_label_now=""
        self.preview_points={};self.preview_states={};self.preview_types={};self.preview_count="";self.opening_hint="";self.opening_camera=False
        self.projection_points={}
        self.visual_reference = None
        self.mapping_pose_ok = False
        self.board_sample = None
        self.board_store = BoardMappingStore(manual.robot_master.ROOT)
        self.board_mapping = None
        self.board_load_error = ""
        self._connect_lock = threading.Lock()
        self.board_config_busy = False
        self.board_mapping_error = ""
        self.board_draft = None
        try:
            self.board_mapping = self.board_store.load()
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.board_load_error = f"无法加载棋盘点位。{error}"
        self.preview_epoch=0;self.auto_tried=set()
        self.live_board=BoardPanel(self);self.game_mode.set(2);self.detection_mode=2
        root.title("Verity Robot · 象棋对弈")
        root.minsize(730,470);root.geometry(f"{min(1140,root.winfo_screenwidth()-45)}x{min(690,root.winfo_screenheight()-90)}")
        self.live_board.show(True)
        self.board_finish_leave=lambda:finish_leave(self)
        self.render_chess_preview=lambda image:picture(self.panel,image, self.live_board.camera)
        self.live_board.refresh()
        root.after(80,lambda: self.refresh_cameras() if not self.closed else None)
    def reload_camera(self):
        if self.closed or self.board_job or self.board_config_busy or self.opening_camera:
            return
        self.game_message = ""
        selected = getattr(self, "_camera_choices", {}).get(self.camera_label_now)
        if selected is None:
            self.auto_tried.clear()
        def reopen(choices):
            if selected is None:
                return
            label = next((label for label, camera in choices.items() if camera.key == selected.key), None)
            if label is None:
                self.camera_label_now = ""
                self.game_message = f"找不到 {selected.name}。接好相机后点「刷新相机」。"
                return
            self.pick_camera(label)
        self.refresh_cameras(on_ready=reopen)
    def pick_camera(self,label):
        if self.closed or self.board_job or self.board_config_busy or self.opening_camera:return
        choice=getattr(self,"_camera_choices",{}).get(label)
        if choice is None:return
        audit("vision_camera_requested", status="REQUESTED", camera=label)
        self.mapping_pose_ok = False
        self.board_sample = self.board_draft = None
        self.visual_reference = None
        self.board_mapping_error = ""
        self.preview_epoch+=1;self.detect_flag=False;self.chess_board_ready=False;self.preview_points={};self.preview_count=""
        self.preview_states={};self.preview_types={};self.opening_hint="";self.projection_points={}
        self.board_feed.invalidate();self.auto_tried.add(label);self.camera_label_now=label
        self.live_board.camera.configure(image="", text="等待相机画面")
        self.live_board.camera.pyimage1 = None
        self.live_board.last_image = self.live_board.last_timing = None
        self.opening_camera=True;self.game_message=""
        self.cameraselect.set(label);self.open_camera(choice)
    def refresh(self):
        # Process the original camera selection and window events.
        result=old_poll(self)
        if self.closed:return result
        if self.opening_camera and (self.preview_running or str(self.refresh_camera.cget("state"))=="normal"):
            self.opening_camera=False
            audit("vision_camera_connection", status="CONNECTED" if self.capture else "FAILED",
                  level="INFO" if self.capture else "ERROR", camera=self.camera_label_now)
        choices=getattr(self,"_camera_choices",{})
        if not self.capture and not self.opening_camera and not self.auto_tried and choices:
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
        from robot.game_decoder import DiscReader
        locator=Locator();reader=ColourReader();typed=None
        previous=reference=cached=None;last_scan=last_read=last_shell=0.;recent=[]
        boxes = []
        last_attempt = 0.
        last_revalidation = 0.
        last_refine = 0.
        missing_shell_since = None
        pose = None
        failure = []
        changed = threading.Event()
        stopped = threading.Event()
        preview = self.live_board
        latest = None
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
                current_time = time.monotonic()
                if (self.board_job is None and not self.board_config_busy and
                        current_time-last_revalidation >= 1.5):
                    last_revalidation = current_time
                    revalidate_locked_board(self,epoch)
                packet = latest
                if packet is None or packet[1] is last_frame:
                    continue
                now,raw = packet
                last_frame = raw
                recent=(recent+[raw])[-3:]
                mapping = self.board_mapping
                active = mapping is not None and mapping.camera == repr(getattr(self,"_camera_key",None))
                if active and tuple(mapping.shape) != raw.shape[:2]:
                    self.mapping_pose_ok = False
                if self.board_job is None and now-last_shell > .30:
                    last_shell = now
                    shell = locate_board(raw)
                    if shell is None:
                        boxes.clear()
                        self.board_sample = None
                        if missing_shell_since is None:
                            missing_shell_since = now
                        if (active and not self.mapping_pose_ok and not self.board_mapping_error
                                and now - missing_shell_since >= 3.):
                            self.board_mapping_error = "未能确认棋盘外框，请让四条黑边完整入镜并移开遮挡。"
                    else:
                        missing_shell_since = None
                        if boxes and not same_pose(boxes[-1],shell):
                            boxes.clear()
                            self.board_sample = None
                        boxes = (boxes+[shell])[-3:]
                        if len(boxes) == 3 and all(same_pose(boxes[0],p) for p in boxes):
                            shell = np.float32(np.median(boxes,axis=0))
                            self.board_sample = now,raw,shell
                            camera = repr(getattr(self,"_camera_key",None))
                            if active and not same_pose(mapping.shell,shell):
                                if grid_matches(raw,logical_corners(shell,mapping.size)):
                                    self.mapping_pose_ok = False
                                    try:
                                        if not self.board_store.was_moved(mapping):
                                            self.board_store.mark_moved(mapping)
                                    except OSError as error:
                                        self.board_mapping_error = str(error)
                            if now-last_attempt >= 1.5 and not self.board_config_busy:
                                last_attempt = now
                                update_registration(self,epoch,raw,shell,camera)
                display = self.board_draft or (mapping if self.mapping_pose_ok or self.board_job else None)
                if (display is not None and display.camera == repr(getattr(self,"_camera_key",None))
                        and tuple(display.shape) == raw.shape[:2]):
                    mapping = display
                    active = True
                    pose = mapping.corners
                elif self.board_job is None:
                    active = False
                    if self.board_sample is not None:
                        pose = self.board_sample[2]
                    elif len(recent)==3 and now-last_scan>(4. if cached is not None else .5):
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
                if pose is not None:
                    visual = self.visual_reference
                    if (self.board_job is None and now-last_refine>.75
                            and (visual is None or not same_pose(visual[0],pose))):
                        last_refine = now
                        refined = [p for f in recent if (p := refine_grid_corners(f,pose)) is not None]
                        if len(refined)>=2 and all(same_pose(refined[0],p) for p in refined[1:]):
                            self.visual_reference = visual = (pose,np.float32(np.median(refined,axis=0)))
                    outline = self.board_reference.corners if self.board_job and self.board_reference else (
                        visual[1] if visual is not None and same_pose(visual[0],pose) else pose)
                    matrix = board_transform(outline)
                    mat = np.linalg.inv(matrix)
                    pts = transform_points(mat,list(map(grid_point,SQUARES)))
                    self.projection_points = dict(zip(SQUARES,pts))
                elif self.board_job is None:
                    self.projection_points = {}
                self.chess_board_ready=pose is not None
                if (pose is not None and len(recent)==3 and preview.game.phase in PREVIEW_PHASES
                        and now-last_read>.65):
                    corners = pts[[0,8,89,81]]
                    prepared = [recognition_frame(frame) for frame in recent]
                    observed = [reader.inspect(frame,corners) for frame in prepared]
                    vis = np.logical_and.reduce([v[2] for v in observed])
                    images = [rectify(frame,matrix) for frame in recent]
                    flat = images[-1]
                    game = preview.game
                    expected = colours(cells_from(game.cells)) if game.confirmed else standard
                    states,certain = board_evidence(observed,flat,expected,images=images)
                    observed_states = dict(zip(SQUARES,map(int,np.where(certain,states,3))))
                    layout = preview_layout(observed_states,game.cells,game.legal if game.confirmed else legal_plays(OPENING))
                    types = {}
                    if any(piece in ("+", "-") for piece in layout.values()):
                        if typed is None:
                            typed = DiscReader()
                        types = preview_piece_types(typed,prepared,corners,layout)
                    height = mapping.heights[0] if active else None
                    positions = {p:(pt,mapping.xyz(p,height) if height is not None else None,False)
                                 for p,pt in zip(SQUARES,pts)}
                    for i in np.flatnonzero(certain & (states!=0)):
                        p = SQUARES[i]
                        rim = piece_center(flat,grid_point(p))
                        if rim is not None:
                            pixel = transform_points(mat,[(rim.x,rim.y)])[0]
                            positions[p] = pixel,positions[p][1],True
                    self.preview_points = positions
                    self.preview_types = types
                    self.preview_states = observed_states
                    self.preview_count=f"红 {sum(states==1)} · 黑 {sum(states==2)}" if vis.all() else "棋盘边缘未入镜"
                    different=[coord(SQUARES[j]) for j in np.flatnonzero(certain & (states!=standard))]
                    self.opening_hint=("开局待核对格位 "+"、".join(different[:8]) if different else "")
                    last_read=now
                elif pose is None and preview.game.phase in PREVIEW_PHASES:
                    self.preview_points={};self.preview_states={};self.preview_types={};self.preview_count="";self.opening_hint=""
        finally:
            stopped.set()
            worker.join(timeout=3.1)
    def update_registration(self, epoch, raw, shell, camera):
        store = self.board_store
        previous = self.board_mapping
        try:
            key = calibration_key(store.root)
            fresh_fixture = store.recent_fixture(key)
            same = (previous is not None and previous.camera==camera and tuple(previous.shape)==raw.shape[:2]
                    and same_pose(previous.shell,shell))
            if same and fresh_fixture <= previous.fixture and not store.issue(previous):
                self.board_mapping_error = ""
                self.mapping_pose_ok = True
                self.board_draft = None
                return
            size = (previous.size if previous is not None and fresh_fixture <= previous.fixture
                    else DEFAULT_DIMENSIONS)
            outline = logical_corners(shell,size)
            if not grid_matches(raw,outline) and refine_grid_corners(raw,outline) is None:
                self.board_mapping_error = "棋线暂未确认，请保持棋盘静止并让四边完整入镜。"
                return
            reference = previous or self.board_draft
            candidate = store.automatic_registration(reference,raw,shell,camera)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            if self.board_draft is not None and not same_pose(self.board_draft.shell,shell):
                self.board_draft = None
            self.board_mapping_error = str(error)
            return
        stage_validation(self,epoch,candidate)

    def revalidate_locked_board(self, epoch):
        previous = self.board_mapping
        if previous is None or previous.camera != repr(getattr(self,"_camera_key",None)):
            return
        try:
            candidate = self.board_store.revalidation(previous)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self.board_mapping_error = str(error)
            return
        if candidate is not None:
            stage_validation(self,epoch,candidate,previous=previous)

    def stage_validation(self, epoch, candidate, *, previous=None, complete=None):
        store = self.board_store
        self.board_draft = candidate
        self.board_config_busy = True
        task = Task("点位微调" if complete else "棋盘定位", points=len(candidate.xy))
        task.state("QUEUED")
        if previous is None:
            self.mapping_pose_ok = False

        def finish(error):
            with task.activate():
                finish_result(error)
                if self.board_mapping is candidate:
                    audit("board_registered", status="VERIFIED", points=len(candidate.xy))
                    task.state("SUCCEEDED")
                elif error:
                    task.state("FAILED", error=error)
                else:
                    task.state("CANCELLED", result=self.board_mapping_error or "候选棋盘未应用")

        def finish_result(error):
            self.board_config_busy = False
            if self.closed or self.preview_epoch != epoch or self.board_job:
                if complete and not self.closed:
                    complete("棋盘状态已变化，请重新复测。")
                return
            if error:
                if complete:
                    self.board_draft = None
                    complete(error)
                else:
                    self.board_mapping_error = error
                return
            try:
                current = self.board_sample
                if (calibration_key(store.root) != candidate.calibration
                        or validation_key(store.root) != candidate.validation):
                    if complete:
                        self.board_draft = None
                        complete("校准、舵机限位或取放高度已变化，请重新复测。")
                    return
                if previous is None:
                    if (current is None or time.monotonic()-current[0] > 2.
                            or not same_pose(current[2],candidate.shell)
                            or current[1].shape[:2] != candidate.shape):
                        self.board_mapping_error = "已完成路径校验，等待相机重新确认棋盘位置。"
                        return
                elif (self.board_mapping is not previous or store.was_moved(previous)
                        or store.recent_fixture(previous.calibration) > previous.fixture
                        or (complete and not self.mapping_pose_ok)):
                    self.board_draft = None
                    if complete:
                        complete("棋盘位置已变化，请重新复测。")
                    return
                store.save(candidate)
                self.board_mapping = candidate
                self.board_draft = None
                self.board_mapping_error = ""
                if previous is None:
                    self.mapping_pose_ok = True
            except (OSError, ValueError, RuntimeError) as error:
                if complete:
                    self.board_draft = None
                    complete(str(error))
                else:
                    self.board_mapping_error = str(error)
                return
            if complete:
                complete("")

        def validate():
            with task.activate():
                task.state("RUNNING")
                validate_board()

        def validate_board():
            link = None
            error = ""
            try:
                link = manual.ManualRobot()
                if link.connect_robot()!=0:
                    raise RuntimeError("已计算棋盘坐标。请在机械臂控制窗口开启「下棋&抓取」以校验点位。")
                link.client.settimeout(20)
                payload = json.dumps([candidate.xy[p] for p in SQUARES],separators=(",",":"))
                arm_reply(link,"chess validate "+payload)
            except (OSError, ValueError, RuntimeError) as problem:
                error = str(problem)
            finally:
                try:
                    if link is not None:
                        link.close()
                finally:
                    self.events.put((finish,error))

        threading.Thread(target=validate,daemon=True,name="xiangqi-board-validation").start()

    def validate_point_adjustment(self, previous, candidate, complete):
        stage_validation(self,self.preview_epoch,candidate,previous=previous,complete=complete)

    def connect(self,mode):
        if mode != 2 or not self._connect_lock.acquire(blocking=False):
            return False
        try:
            if self.closed or self.board_job or self.board_config_busy or self.connect_flag:
                return False
            return probe(self,self.live_epoch)
        finally:
            self._connect_lock.release()

    def probe(self, epoch):
        link=manual.ManualRobot()
        try:
            if link.connect_robot()!=0:return False
            link.client.settimeout(3)
            arm_reply(link,"chess ready")
        except RuntimeError as error:
            return str(error)
        except (OSError, ValueError):
            return "无法确认吸嘴起点，请检查机械臂控制窗口。"
        finally:link.close()
        if self.closed or self.live_epoch != epoch:
            return False
        self.game_message="";self.live_epoch+=1;self.confirmed_link=self.connect_flag=True
        self.robot_master=None;return True
    def finish_leave(self):
        speech = getattr(self.live_board, "game_speech", None)
        if speech is not None:
            speech.stop()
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
            audit("game_stop_requested", task_id=getattr(self,"_audit_game_task",None), status="REQUESTED",
                  end_game=end_game)
            self.board_leaving=True;self.board_job[0].set();self.board_job[1].set()
            self.live_board.game.phase=("instruction_stopping" if self.live_board.instruction_running else "stopping")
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
        offset_x = (target.winfo_width()-frame.shape[1])/2
        offset_y = (target.winfo_height()-frame.shape[0])/2
        target._point_pixels = {p:(x+offset_x,y+offset_y) for p,(x,y) in grid.items()}
        if len(grid)==90:
            for row in range(10):
                cv2.line(frame,grid[0,row],grid[8,row],(98,144,112),1,cv2.LINE_AA)
            for col in range(9):
                cv2.line(frame,grid[col,0],grid[col,4],(98,144,112),1,cv2.LINE_AA)
                cv2.line(frame,grid[col,5],grid[col,9],(98,144,112),1,cv2.LINE_AA)
                if col in (0,8):
                    cv2.line(frame,grid[col,4],grid[col,5],(98,144,112),1,cv2.LINE_AA)
            if board.show_grid.get():
                for p,point in grid.items():
                    cv2.circle(frame,point,2,(220,235,55),-1,cv2.LINE_AA)
                    if p != g.selected:
                        cv2.putText(frame,coord(p),(point[0]+3,point[1]-4),
                                    cv2.FONT_HERSHEY_SIMPLEX,.31,(220,235,55),1,cv2.LINE_AA)
        coordinates=owner.preview_points if g.phase in PREVIEW_PHASES else (g.coordinates or owner.preview_points)
        for p,(pixel,xyz,measured) in coordinates.items():
            if not measured and p!=g.selected:
                continue
            point=tuple(round(float(v)*ratio) for v in pixel)
            color = (50,185,255) if measured else (220,235,55)
            cv2.circle(frame,point,6 if p==g.selected else 3,color,1,cv2.LINE_AA)
            if p==g.selected:
                label=coord(p) if xyz is None else f"{coord(p)} ({xyz[0]:.1f},{xyz[1]:.1f}) mm"
                cv2.putText(frame,label,(point[0]+6,point[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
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
    cls.validate_point_adjustment=validate_point_adjustment
    namespace["tk_show_img"]=picture
    cls._live_chess_installed = True

