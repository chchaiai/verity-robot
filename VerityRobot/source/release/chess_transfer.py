"""Persistence and transfer geometry for visual Xiangqi."""
import json
from math import hypot, isfinite
from pathlib import Path
from time import time_ns

from robot.calibration_points import atomic_text
from robot.chess_board import MIN_PIECE_TOP_Z, load_piece_top_z, validate_piece_top_z
from robot.pickup_height import PickupHeight, validate_offset

FIXED_STORAGE = (198.0, -200.0, 55.0)
SIDES = {"fixed": "固定收纳点", "left": "左侧", "right": "右侧"}


def slot_name(side, index):
    return SIDES[side] if side == "fixed" else f"{SIDES[side]} {index+1} 号槽"


LANDING_LIMIT_MM = 2.0
MAX_CONTACT_ABOVE_TOP_MM = 5.0


def validate_contact_z(z, top):
    z = validate_piece_top_z(z)
    ceiling = top + MAX_CONTACT_ABOVE_TOP_MM
    if z > ceiling:
        raise ValueError(f"取子接触 Z 最高为 {ceiling:g} mm。")
    return z


class Settings:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "xiangqi_transfer.json"
        self.journal = self.root / "xiangqi_recovery.json"

    def read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            data = {"version": 1, "side": "fixed", "place": 0.0, "slots": {"left": [], "right": []}}
        if (data["version"] != 1 or data["side"] not in SIDES
                or not {"left", "right"} <= data["slots"].keys() <= SIDES.keys()):
            raise ValueError("收纳设置格式无效。")
        data["slots"].setdefault("fixed", [{"point": list(FIXED_STORAGE), "state": "empty"}])
        fixed = data["slots"]["fixed"]
        if len(fixed) != 1 or tuple(fixed[0]["point"]) != FIXED_STORAGE:
            raise ValueError("固定收纳点坐标无效。")
        validate_offset(data["place"])
        for slots in data["slots"].values():
            for slot in slots:
                if (slot["state"] not in ("empty", "reserved", "occupied")
                        or len(slot["point"]) != 3 or not all(isfinite(q) for q in slot["point"])):
                    raise ValueError("收纳槽坐标或状态无效。")
        return data

    def save(self, data):
        atomic_text(self.path, json.dumps(data, allow_nan=False) + "\n")

    def heights(self):
        top = load_piece_top_z(self.root)
        config = self.read()
        pick = config["pick_contact_z"] if "pick_contact_z" in config else top + PickupHeight(self.root).read()
        place = top + config["place"]
        return validate_contact_z(pick, top), validate_piece_top_z(place)

    def reserve(self, *, side=None):
        data = self.read()
        side = data["side"] if side is None else side
        if side == "fixed":
            return "fixed",0,FIXED_STORAGE
        for index, slot in enumerate(data["slots"][side]):
            if slot["state"] == "empty":
                slot["state"] = "reserved"
                self.save(data)
                return side, index, tuple(slot["point"])
        raise ValueError(f"{SIDES[side]}没有已示教的空槽，请核对收纳区。")

    def mark(self, side, index, state):
        if side == "fixed":
            return
        data = self.read()
        data["slots"][side][index]["state"] = state
        self.save(data)

    def record(self, data):
        atomic_text(self.journal, json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")

    def archive_move(self, state):
        path = self.root / "xiangqi_moves.jsonl"
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(state, ensure_ascii=False, allow_nan=False) + "\n")

    def pending(self):
        try:
            return json.loads(self.journal.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None

    def clear(self):
        self.journal.unlink(missing_ok=True)

    def abandon(self):
        """Retire the motion journal without releasing its physical storage slot."""
        archive=self.journal.with_name(f"xiangqi_ended_{time_ns()}.json")
        try:
            self.journal.rename(archive)
        except FileNotFoundError:
            pass


def transfer(source, target, park, *, clearance_z=None, elevated_target=False):
    floor = max(source[2], target[2] if clearance_z is None else clearance_z)
    level = max(floor + 30, target[2] + (5 if elevated_target else 30))
    a = ("move", source[0], source[1], level)
    b = ("move", target[0], target[1], level)
    lift = [a, ("move", *source), ("pick",), a]
    place = [b, ("move", *target), ("down",), b, ("move", *park)]
    return lift, place


def open_setup(controller, root):
    from tkinter import Toplevel, StringVar, ttk
    previous = getattr(controller, "_tray_dialog", None)
    if previous is not None and previous.winfo_exists():
        previous.lift()
        return
    top = controller._tray_dialog = Toplevel(controller.root)
    top.title("棋盘高度与收纳示教")
    top.transient(controller.root)
    box = ttk.Frame(top, padding=14)
    box.grid(sticky="nsew")
    box.columnconfigure(1, weight=1)
    store = Settings(root)
    config = store.read()
    status = StringVar(master=top)
    base = load_piece_top_z(root)
    try:
        current_pick, _ = store.heights()
        saved_pick = f"{current_pick:g}"
    except ValueError as error:
        saved_pick = ""
        status.set(str(error))
    pick = StringVar(master=top, value=saved_pick)
    place = StringVar(master=top, value=str(config["place"]))
    side = StringVar(master=top, value=SIDES[config["side"]])
    ttk.Label(box, text=f"标定棋面 Z {base:g} mm。取子 Z 越小，吸嘴越低。").grid(
        row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(box, text="取子接触 Z（mm）").grid(row=1, column=0, sticky="w", pady=3)
    ttk.Spinbox(box, textvariable=pick, from_=MIN_PIECE_TOP_Z,
                to=base + MAX_CONTACT_ABOVE_TOP_MM, increment=.5, width=10).grid(row=1, column=1, sticky="w")
    ttk.Button(box, text="读取当前目标 Z", command=lambda: read_contact()).grid(
        row=1, column=2, sticky="w")
    ttk.Label(box, text="落子高度偏移（mm）").grid(row=2, column=0, sticky="w", pady=3)
    ttk.Spinbox(box, textvariable=place, from_=-5, to=5, increment=.5, width=10).grid(
        row=2, column=1, sticky="w")
    ttk.Label(box, text="吃子收纳位置").grid(row=3, column=0, sticky="w")
    ttk.Combobox(box, state="readonly", values=list(SIDES.values()), textvariable=side, width=12).grid(
        row=3, column=1, sticky="w", pady=3)
    tree = ttk.Treeview(box, columns=("side", "xyz", "state"), show="headings", height=5, selectmode="browse")
    for key, title, width in (("side", "槽位", 80), ("xyz", "X、Y、Z（mm）", 180), ("state", "状态", 80)):
        tree.heading(key, text=title)
        tree.column(key, width=width)
    tree.grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)

    def refresh():
        children = tree.get_children()
        if children:
            tree.delete(*children)
        for key, slots in config["slots"].items():
            for index, slot in enumerate(slots):
                xyz = "，".join(f"{q:g}" for q in slot["point"])
                label = "连续收纳" if key=="fixed" else {"empty":"空","reserved":"待核对","occupied":"已占用"}[slot["state"]]
                tree.insert("", "end", iid=f"{key}:{index}", values=(slot_name(key,index), xyz, label))

    def ensure_idle():
        if controller.service is not None or controller.action_lock.locked() or controller.motion_pending():
            raise ValueError("请先结束对弈，并等机械臂停止。")

    def chosen_side():
        return next(key for key, label in SIDES.items() if label == side.get())

    def read_contact():
        try:
            ensure_idle()
            controller.require_motion()
            current = controller.current_calibration_position()
            if current is None:
                raise ValueError("请先在机械臂控制窗口对准棋子，再微调到吸嘴刚接触棋面。")
            z = validate_contact_z(round(float(current[0][2]), 2), base)
        except (ValueError, RuntimeError, OSError) as error:
            status.set(str(error))
        else:
            pick.set(f"{z:g}")
            status.set(f"已读取取子接触 Z {z:g} mm。确认吸嘴轻贴棋子后保存。")

    def apply():
        try:
            ensure_idle()
            value = validate_offset(float(place.get()))
            validate_piece_top_z(base + value)
            chosen_pick = validate_contact_z(float(pick.get()), base)
            updated = dict(config, side=chosen_side(), place=value, pick_contact_z=chosen_pick)
            store.save(updated)
            config.update(updated)
        except (ValueError, RuntimeError, OSError) as error:
            status.set(str(error))
        else:
            status.set(f"已保存。取 {chosen_pick:g} mm，放 {base + value:g} mm。")

    def teach():
        try:
            ensure_idle()
            controller.require_motion()
            current = controller.current_calibration_position()
            if current is None:
                raise ValueError("请用控制窗口将吸嘴移到空槽的放子接触位置。")
            point = tuple(round(float(q), 2) for q in current[0])
            validate_piece_top_z(point[2])
            controller.resolve_pose(point)
            controller.resolve_pose((point[0], point[1], point[2] + 30))
            key = chosen_side()
            if key == "fixed":
                raise ValueError("固定收纳点为 X 198、Y −200、Z 55 mm。可选择左侧或右侧另行示教。")
            if any(hypot(point[0]-s["point"][0], point[1]-s["point"][1]) < 20
                   for slots in config["slots"].values() for s in slots):
                raise ValueError("与已示教槽位过近，请示教另一个可独立放子的空槽。")
            config["slots"][key].append({"point": point, "state": "empty"})
            store.save(config)
        except (ValueError, RuntimeError, OSError) as error:
            status.set(str(error))
        else:
            refresh()
            status.set(f"已示教 {SIDES[key]} {len(config['slots'][key])} 号空槽。")

    def emptied():
        selected = tree.selection()
        if not selected:
            return
        key, index = selected[0].split(":")
        if key == "fixed":
            return
        index = int(index)
        try:
            ensure_idle()
            pending = store.pending()
            active = pending.get("slot") if pending else None
            if active and (key, index) == tuple(active[:2]):
                raise ValueError("该槽正用于本次待恢复的搬运。")
            config["slots"][key][index]["state"] = "empty"
            store.save(config)
        except (ValueError, RuntimeError, OSError) as error:
            status.set(str(error))
        else:
            refresh()
            status.set("槽位已标为空。")

    ttk.Button(box, text="记录当前机械臂位置", command=teach).grid(row=5, column=0, sticky="w")
    empty = ttk.Button(box, text="标记选中槽为空", command=emptied)
    empty.grid(row=5, column=1)
    empty.grid_remove()

    def tray_selected(_):
        selected = tree.selection()
        if selected and not selected[0].startswith("fixed:"):
            empty.grid()
        else:
            empty.grid_remove()

    tree.bind("<<TreeviewSelect>>",tray_selected)
    ttk.Button(box, text="保存高度和收纳侧", command=apply).grid(row=5, column=2, sticky="e")
    ttk.Label(box, textvariable=status, wraplength=410, justify="left").grid(
        row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))
    top.bind("<Escape>", lambda _: top.destroy())
    refresh()
