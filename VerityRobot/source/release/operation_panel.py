"""Docked operation history for the Tk controller window."""
from queue import Empty, Queue
from threading import Thread
import json
import tkinter as tk
from tkinter import filedialog, ttk

from robot.operation_history import History, plain, time_key
from robot.operation_log import writer

SOURCES = {"全部": "", "用户操作": "USER", "机械臂与吸盘": "MOTION", "视觉识别": "VISION",
           "USB 与控制通信": "COMMUNICATION", "系统状态": "SYSTEM", "错误与警告": ""}
COPIES = ("选中事件", "筛选结果", "最近 100 条", "全部历史", "指定任务", "指定任务错误")
TASK_TYPES = ("手动搬运", "对弈搬运", "对局", "九点校准", "棋盘定位", "机械臂归位", "手动控制", "故障恢复", "悬停复测", "点位微调")


class Panel:
    def __init__(self, root):
        self.root = tk.Toplevel(root)
        self.root.withdraw()
        self.root.title("操作日志")
        self.root.transient(root)
        self.root.protocol("WM_DELETE_WINDOW", self.root.withdraw)
        self.requests, self.responses = Queue(), Queue()
        self.rows = {}
        self.page = 200
        self.limit = self.page
        self.filters = {}
        self.busy = False
        self.generation = 0
        self.frame = ttk.Frame(self.root, padding=8)
        self.frame._audit_panel = True
        self.frame.pack(fill="both", expand=True)
        self.frame.bind("<Destroy>", self.destroy, add="+")
        heading = ttk.Frame(self.frame)
        heading.pack(fill="x")
        ttk.Button(heading, text="收起日志", command=self.root.withdraw).pack(side="right")
        self.status = tk.StringVar(value="")
        self.health = tk.StringVar()
        ttk.Label(heading, textvariable=self.status).pack(side="left", padx=8)
        ttk.Label(self.frame, textvariable=self.health, foreground="#9a2222", wraplength=680).pack(fill="x")
        self.body = ttk.Frame(self.frame)
        self.body.pack(fill="both", expand=True)
        form = ttk.Frame(self.body)
        form.pack(fill="x")
        self.values = {}
        for col, (label, key, width, options) in enumerate((
            ("类别", "category", 13, tuple(SOURCES)), ("级别", "level", 10, ("", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")),
            ("任务类型", "task_type", 12, ("", *TASK_TYPES)),
            ("任务状态", "result", 12, ("", "CREATED", "QUEUED", "RUNNING", "PAUSED", "RECOVERING", "SUCCEEDED", "FAILED", "CANCELLED")),
            ("关键词", "keyword", 14, ()),
            ("任务 ID", "task_id", 20, ()), ("事件 ID", "event_id", 20, ()),
            ("起始时间", "from", 13, ()), ("结束时间", "to", 13, ()))):
            row, column = divmod(col, 4)
            ttk.Label(form, text=label).grid(row=2*row, column=column, sticky="w", padx=(0, 5))
            value = self.values[key] = tk.StringVar(value="全部" if key == "category" else "")
            field = (ttk.Combobox(form, textvariable=value, values=options, state="readonly", width=width)
                     if options else ttk.Entry(form, textvariable=value, width=width))
            field.grid(row=2*row+1, column=column, sticky="ew", padx=(0, 5))
            field.bind("<Return>", lambda _: self.search())
            if options:
                field.bind("<<ComboboxSelected>>", lambda _: self.search())
        actions = ttk.Frame(self.body)
        actions.pack(fill="x", pady=4)
        ttk.Button(actions, text="查询", command=self.search).pack(side="left")
        ttk.Button(actions, text="查看完整任务", command=self.jump).pack(side="left", padx=3)
        ttk.Button(actions, text="加载较早事件", command=self.older).pack(side="left")
        self.copy_kind = tk.StringVar(value=COPIES[0])
        ttk.Combobox(actions, textvariable=self.copy_kind, values=COPIES, state="readonly",
                     width=12).pack(side="left", padx=(8, 3))
        ttk.Button(actions, text="复制", command=self.copy).pack(side="left")
        ttk.Button(actions, text="导出 JSONL", command=self.export).pack(side="left", padx=3)
        self.errors = tk.BooleanVar()
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(actions, text="仅错误", variable=self.errors, command=self.search).pack(side="left")
        ttk.Checkbutton(actions, text="跟随最新", variable=self.follow).pack(side="left")
        table = ttk.Frame(self.body)
        table.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table, columns=("time","level","source","message","status","task"), show="headings",
                                 height=8, selectmode="extended")
        for column, title, width in zip(self.tree["columns"], ("时间", "级别", "来源", "事件", "状态", "任务 ID"),
                                        (100, 65, 90, 235, 95, 100)):
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, stretch=column == "message", minwidth=45)
        self.tree.tag_configure("ERROR", foreground="#aa2020")
        self.tree.tag_configure("CRITICAL", foreground="#aa2020")
        self.tree.tag_configure("WARNING", foreground="#87520a")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.selection)
        self.tree.bind("<Double-1>", lambda _: self.jump())
        self.tree.bind("<Control-c>", lambda _: self.copy_selected())
        self.detail = tk.Text(self.body, wrap="word", height=4, state="disabled")
        self.detail.pack(fill="x")
        grip = ttk.Label(self.body, text="拖动调整日志高度", cursor="sb_v_double_arrow", takefocus=True)
        grip.pack(anchor="e")
        grip.bind("<ButtonPress-1>", lambda e: setattr(self, "drag", (e.y_root, int(self.tree["height"]))))
        grip.bind("<B1-Motion>", self.resize)
        grip.bind("<Up>", lambda _: self.set_height(int(self.tree["height"])-1))
        grip.bind("<Down>", lambda _: self.set_height(int(self.tree["height"])+1))
        Thread(target=self.worker, name="operation-history", daemon=True).start()
        self.timer = self.root.after(200, self.poll)

    def destroy(self, event):
        if event.widget is self.frame:
            self.root.after_cancel(self.timer)
            self.requests.put(None)

    def resize(self, event):
        start, height = self.drag
        self.set_height(height + (event.y_root-start)//20)

    def set_height(self, height):
        self.tree.configure(height=max(3, min(15, height)))

    def show(self):
        self.root.deiconify()
        self.root.lift()
        self.search()

    def submit(self, kind, payload=None):
        self.requests.put((self.generation, kind, payload))

    def search(self):
        self.filters = {key: value.get().strip() for key, value in self.values.items()}
        cat = self.filters.pop("category")
        self.filters.update(source=SOURCES[cat], warnings=cat == "错误与警告", errors=self.errors.get())
        for key in ("task_id", "event_id"):
            self.filters[key] = self.filters[key].lower().replace("-", "")
        self.generation += 1
        for identifier in self.tree.get_children():
            self.tree.delete(identifier)
        self.rows.clear()
        self.selection()
        self.limit = self.page
        self.cursor = None
        self.busy = True
        self.status.set("正在查询")
        self.submit("page", (self.filters, self.limit, None))

    def older(self):
        if not self.busy and self.rows:
            self.busy = True
            self.submit("older", (self.filters, self.page, self.cursor))

    def get_task(self):
        typed = self.values["task_id"].get().strip().lower().replace("-", "")
        if typed:
            return typed
        return next((self.rows[i]["task_id"] for i in self.tree.selection() if self.rows[i].get("task_id")), None)

    def jump(self):
        task = self.get_task()
        if not task:
            self.status.set("请选择带任务 ID 的事件，或输入任务 ID")
            return
        for value in self.values.values():
            value.set("")
        self.values["category"].set("全部")
        self.values["task_id"].set(task)
        self.errors.set(False)
        self.search()

    def selection(self, _event=None):
        selected = self.tree.selection()
        text = plain(self.rows[selected[0]]) if selected and selected[0] in self.rows else ""
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def clipboard(self, text):
        if not text:
            self.status.set("当前范围没有日志")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.set("已复制日志")

    def copy_selected(self):
        selected = set(self.tree.selection())
        self.clipboard("\n\n".join(plain(self.rows[i]) for i in self.tree.get_children() if i in selected))

    def copy(self):
        mode = COPIES.index(self.copy_kind.get())
        if mode == 0:
            return self.copy_selected()
        filters = self.filters if mode == 1 else {}
        if mode in (4, 5):
            task = self.get_task()
            if not task:
                self.status.set("请选择带任务 ID 的事件，或输入任务 ID")
                return
            filters = {"task_id": task, "errors": mode == 5}
        self.submit("copy", (filters, 100 if mode == 2 else None))

    def export(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".jsonl",
                                            filetypes=[("JSONL", "*.jsonl")], title="导出当前筛选结果")
        if path:
            self.submit("export", (self.filters, path))

    def worker(self):
        history = None
        try:
            while True:
                request = self.requests.get()
                if request is None:
                    return
                generation, kind, payload = request
                try:
                    if history is None:
                        history = History()
                    more = history.sync()
                    while more and kind in ("copy","export"):
                        more = history.sync()
                    if kind in ("page","older"):
                        filters, limit, cursor = payload
                        result = list(history.query(filters, limit=limit, before=cursor, newest=True))
                        summary = history.task_summary(filters["task_id"]) if filters.get("task_id") else None
                        self.responses.put((generation, kind, (result, summary)))
                    elif kind == "copy":
                        filters, limit = payload
                        rows = history.query(filters, limit=limit, newest=limit is not None)
                        if limit is not None:
                            rows = reversed(list(rows))
                        self.responses.put((generation, kind, "\n\n".join(plain(row) for _, row in rows)))
                    elif kind == "export":
                        filters, path = payload
                        with open(path, "w", encoding="utf8") as stream:
                            for _, row in history.query(filters):
                                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                        self.responses.put((generation, "notice", "已导出日志"))
                except Exception as error:
                    self.responses.put((generation, "error", str(error)))
        finally:
            if history is not None:
                history.close()

    def render(self, kind, result, summary):
        follow = self.follow.get() and self.tree.yview()[1] >= .995
        if kind == "page" and len(self.rows) > self.page:
            result = [(key, row) for key, row in result if key[1] not in self.rows]
        elif kind == "page":
            desired = {key[1] for key, _ in result}
            for identifier in self.rows.keys() - desired:
                self.tree.delete(identifier)
                del self.rows[identifier]
        order = self.tree.get_children()
        end = (time_key(self.rows[order[-1]]["timestamp"]), order[-1]) if order else None
        rebuild_order = kind == "page" and end and any(key < end for key, row in result if key[1] not in self.rows)
        for key, row in (result if kind == "older" else reversed(result)):
            identifier = key[1]
            if identifier in self.rows:
                continue
            task = row.get("task_id") or ""
            label = row["message"].replace("\n"," ")
            self.tree.insert("", 0 if kind == "older" else "end", iid=identifier, tags=(row["level"],),
                             values=(row["timestamp"][11:23],row["level"],row["source"],label,
                                     row.get("status") or "",task[:12]))
            self.rows[identifier] = row
        if rebuild_order:
            for index, identifier in enumerate(sorted(self.rows, key=lambda i:(time_key(self.rows[i]["timestamp"]), i))):
                self.tree.move(identifier, "", index)
        ids = self.tree.get_children()
        if len(ids) > 1200:
            discarded = ids[:len(ids)-1200] if kind == "page" and follow else ids[1200:]
            for identifier in discarded:
                self.tree.delete(identifier)
                del self.rows[identifier]
        ids = self.tree.get_children()
        if ids:
            row = self.rows[ids[0]]
            self.cursor = time_key(row["timestamp"]), ids[0]
        if kind == "page" and follow:
            self.tree.yview_moveto(1)
        if not self.status.get().startswith(("已复制", "已导出")):
            self.status.set(f"{summary[0]} · {summary[1]} · {summary[-1]} 条事件" if summary
                            else f"显示 {len(self.rows)} 条事件")

    def poll(self):
        if writer.failure is not None:
            self.health.set(writer.failure)
        try:
            while True:
                generation, kind, value = self.responses.get_nowait()
                if generation != self.generation and kind in ("page","older"):
                    continue
                if kind == "copy":
                    self.clipboard(value)
                elif kind == "notice":
                    self.status.set(value)
                elif kind == "error":
                    self.busy = False
                    self.health.set("日志查询或导出失败 · "+value)
                else:
                    self.busy = False
                    self.render(kind, *value)
        except Empty:
            pass
        if self.root.winfo_viewable() and not self.busy:
            self.busy = True
            self.submit("page", (self.filters, self.page, None))
        self.timer = self.root.after(650, self.poll)
