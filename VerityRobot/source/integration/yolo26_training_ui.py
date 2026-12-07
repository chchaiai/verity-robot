"""Tk training window for the original Verity Robot application."""

from datetime import datetime
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4


DEFAULT_TRAINING_ROOT = Path(r"../source/training")
RESULT_PREFIX = "VERITY_ROBOT_TRAIN_RESULT "
PROGRESS_PREFIX = "VERITY_ROBOT_TRAIN_PROGRESS "
TUNE_PROGRESS = "VERITY_ROBOT_TUNE_PROGRESS "
TUNE_RESULT = "VERITY_ROBOT_TUNE_RESULT "
ANSI_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
EPOCH_LINE = re.compile(r"^\s*(\d+)/(\d+)\s+\d+(?:\.\d+)?G")


def _child_environment(bundle):
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    if bundle:
        base = os.path.normcase(os.path.abspath(bundle))
        paths = env.get("PATH", "").split(os.pathsep)
        cleaned = []
        for entry in paths:
            absolute = os.path.normcase(os.path.abspath(entry.strip('"')))
            if absolute != base and not absolute.startswith(base + os.sep):
                cleaned.append(entry)
        env["PATH"] = os.pathsep.join(cleaned)
    return env


def _spawn_trainer(command, training_root):
    bundle = getattr(sys, "_MEIPASS", None)
    options = dict(
        cwd=str(training_root),
        env=_child_environment(bundle),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if not bundle or os.name != "nt":
        return subprocess.Popen(command, **options)
    # The Python outside the original bundle must load its own runtime DLLs.
    import ctypes

    set_dll_directory = ctypes.windll.kernel32.SetDllDirectoryW
    set_dll_directory(None)
    try:
        return subprocess.Popen(command, **options)
    finally:
        set_dll_directory(str(bundle))


def _terminate_owned_worker(process):
    if process is None or process.poll() is not None:
        return
    if os.name != "nt":
        process.terminate()
        return
    # Keep the process handle alive while taskkill resolves its owned PID tree.
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    taskkill = system_root / "System32" / "taskkill.exe"
    result = subprocess.run(
        [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
        cwd=str(system_root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW,
        encoding="oem",
        errors="replace",
        timeout=5,
    )
    if result.returncode and process.poll() is None:
        raise OSError(result.stdout.strip() or f"taskkill 返回码 {result.returncode}")


def _read_event(line, prefix):
    try:
        event = json.loads(line[len(prefix):])
    except ValueError:
        return {}
    return event if isinstance(event, dict) else {}


def open_training_window(parent, training_root=None, on_model=None):
    """Open or focus the training window, optionally passing an ONNX path to on_model."""
    parent = parent.winfo_toplevel()
    window = getattr(parent, "_yolo26_training_window", None)
    if window is not None and window.winfo_exists():
        window.deiconify()
        window.lift()
        window.focus_set()
        return window
    directory = training_root or os.environ.get("VERITY_ROBOT_TRAINING_ROOT") or DEFAULT_TRAINING_ROOT
    window = _TrainingWindow(parent, Path(directory).resolve(), on_model)
    parent._yolo26_training_window = window
    return window


class _TrainingWindow(tk.Toplevel):
    def __init__(self, parent, training_root, on_model):
        super().__init__(parent)
        self.training_root = training_root
        self.on_model = on_model
        self.events = queue.Queue()
        self.cancel_requested = threading.Event()
        self.process = None
        self.running = False
        self.close_after_stop = False
        self.poll_id = None
        self.last_epoch_seen = None
        self.result = None
        self.search_directory = None

        self.title("棋子识别训练")
        if parent.winfo_viewable():
            self.transient(parent)
        self.geometry("860x650")
        self.minsize(630, 530)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Destroy>", self._destroyed, add="+")
        self.bind("<Control-Return>", self._start_shortcut)

        self.experiment_default = training_root / "dataset-owner-shuffled-20261126" / "data.yaml"
        self.manual_default = self.experiment_default
        self.dataset = tk.StringVar(self, str(self.experiment_default))
        self.epochs = tk.StringVar(self, "40")
        self.batch = tk.StringVar(self, "4")
        self.imgsz = tk.StringVar(self, "640")
        self.mode = tk.StringVar(self, "tune")
        self.grid_hint = tk.StringVar(self, "先检查采集来源、标注和相似图片，再按可用显存分配训练预算。")
        self.plan_line = tk.StringVar(self, "等待数据检查")
        self.inspected = None
        self.status = tk.StringVar(self, "就绪")
        self.form_error = tk.StringVar(self)
        self.progress = tk.DoubleVar(self, 0)
        self._build()
        self._update_mode()
        self.dataset.trace_add("write", self._dataset_changed)
        self._set_running(False)
        self.dataset_entry.focus_set()
        self.poll_id = self.after(80, self._poll)

    def _build(self):
        body = ttk.Frame(self, padding=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(4, weight=1)

        header = ttk.Frame(body)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ttk.Label(header, text="棋子识别训练", font=("Microsoft YaHei UI", 16, "bold")).pack(side="left")
        ttk.Label(header, text="YOLO26").pack(side="right", padx=(12, 0))

        form = ttk.LabelFrame(body, text="训练设置", padding=12)
        form.grid(row=1, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="数据集配置").grid(row=0, column=0, padx=(0, 10), sticky="w")
        self.dataset_entry = ttk.Entry(form, textvariable=self.dataset, width=24)
        self.dataset_entry.grid(row=0, column=1, sticky="ew")
        self.browse = ttk.Button(form, text="浏览…", command=self._browse)
        self.browse.grid(row=0, column=2, padx=(8, 0))
        modes = ttk.Frame(form)
        modes.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.mode_buttons = []
        for title, mode in (("分组实验", "tune"), ("手动训练", "manual")):
            button = ttk.Radiobutton(modes, text=title, value=mode, variable=self.mode, command=self._update_mode)
            button.pack(side="left", padx=(0, 14))
            self.mode_buttons.append(button)
        self.manual_params = ttk.Frame(form)
        self.manual_params.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.epoch_entry = self._spinbox(self.manual_params, 0, "轮数上限", self.epochs, 1, 300)
        self.batch_entry = self._spinbox(self.manual_params, 2, "批大小", self.batch, 1, 32)
        self.size_entry = self._spinbox(self.manual_params, 4, "输入尺寸", self.imgsz, 320, 1280, 32)

        self.grid_params = ttk.Frame(form)
        self.grid_params.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.grid_params.columnconfigure(0, weight=1)
        ttk.Label(self.grid_params, textvariable=self.plan_line, font=("Microsoft YaHei UI", 10, "bold"),
                  foreground="#205754").grid(row=0, column=0, sticky="w")
        hint = ttk.Label(self.grid_params, textvariable=self.grid_hint, justify="left")
        hint.grid(row=1, column=0, sticky="ew", pady=(3, 0))
        hint.bind("<Configure>", lambda e: hint.configure(wraplength=max(200, e.width-4)))
        ttk.Label(form, textvariable=self.form_error, foreground="#a4262c", wraplength=490).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(6, 0)
        )

        controls = ttk.Frame(body)
        controls.grid(row=2, column=0, sticky="ew", pady=(12, 8))
        self.start_button = ttk.Button(controls, text="开始训练", command=self._start)
        self.start_button.pack(side="left")
        self.audit_button = ttk.Button(controls, text="检查数据", command=self._audit)
        self.audit_button.pack(side="left", padx=(8, 0))
        self.resume_button = ttk.Button(controls, text="打开实验…", command=self._restore)
        self.resume_button.pack(side="left", padx=(8, 0))
        self.stop_button = ttk.Button(controls, text="停止训练", command=self._stop, state="disabled")
        self.stop_button.pack(side="left", padx=(8, 12))
        self.status_label = ttk.Label(controls, textvariable=self.status)
        self.status_label.pack(side="left", fill="x", expand=True)
        self.status_label.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(120, e.width)))
        self.bar = ttk.Progressbar(body, variable=self.progress, maximum=100)
        self.bar.grid(row=3, column=0, sticky="ew", pady=(0, 10))

        panel = ttk.LabelFrame(body, text="阶段与训练记录", padding=(8, 6))
        panel.grid(row=4, column=0, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        self.log = tk.Text(
            panel, width=1, height=8, wrap="word", font="TkFixedFont", state="disabled", padx=5, pady=4
        )
        self.log.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=self.log.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scrollbar.set)

        footer = ttk.Frame(body)
        footer.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        self.folder_button = ttk.Button(
            footer, text="打开输出目录", command=self._open_output, state="disabled"
        )
        self.folder_button.pack(side="left")
        self.report_button = ttk.Button(footer, text="查看实验报告", command=self._open_report, state="disabled")
        self.report_button.pack(side="left", padx=(8, 0))
        if self.on_model is not None:
            self.apply_button = ttk.Button(
                footer, text="应用本次模型", command=self._apply_result, state="disabled"
            )
            self.apply_button.pack(side="right")
            self.choose_model = ttk.Button(footer, text="选择已有模型…", command=self._select_model)
            self.choose_model.pack(side="right", padx=(0, 8))
        self._append("三组均使用 G 盘 chess_trainset 中的本人原图。按录像和手机连拍重新分组，数据检查显示各组数量。测试在新模型锁定后执行一次。")

    def _dataset_changed(self, *_):
        if self.running:
            return
        self.inspected = None
        self.search_directory = None
        self.result = None
        self.plan_line.set("等待数据检查")
        self.grid_hint.set("先检查采集来源、标注和相似图片，再按可用显存分配训练预算。")
        self.progress.set(0)
        self._set_running(False)

    def _phase_message(self, message):
        if self.search_directory:
            try:
                state = json.loads((self.search_directory / "experiment.json").read_text(encoding="utf-8"))
                self._show_counts(state)
                if (self.search_directory / "report.html").is_file():
                    self.report_button.configure(state="normal")
                protocol = json.loads((self.search_directory / "protocol.json").read_text(encoding="utf-8"))["plan"]
                if protocol.get("selection_method") == "heldout":
                    self.grid_hint.set("{} 组候选按验证录像逐轮筛选，入围配置各用 {} 个种子。".format(
                        len(protocol["candidates"]),len(protocol["seeds"])))
                else:
                    self.grid_hint.set("网格选取 {} 组候选，每组 {} 折，分配 {} 轮；入围配置使用 {} 个随机种子。".format(
                        len(protocol["candidates"]), protocol["folds"], "、".join(map(str, protocol["budgets"])), len(protocol["seeds"])))
            except (OSError, ValueError, KeyError):
                pass
        matched = re.fullmatch(r"(C\d+)-(fold|validation)-(\d+)", message)
        if matched:
            candidate, phase, index = matched.groups()
            return f"交叉验证 · {candidate} · 第 {index} 折" if phase == "fold" else f"独立验证 · {candidate} · 种子 {index}"
        return "使用训练集与验证集合并重训" if message == "final" else message

    def _audit(self):
        if self.running:
            return
        data = Path(self.dataset.get().strip().strip('"'))
        if not data.is_file():
            self._config_error(self.dataset_entry, "请选择可读取的数据集 YAML 文件。")
            return
        self._start_tuning(data.resolve(), audit=True)

    def _restore(self):
        selected = filedialog.askdirectory(parent=self, title="打开已有实验目录", initialdir=str(self.training_root / "runs"))
        if selected:
            self._load_experiment(Path(selected))

    def _load_experiment(self, folder):
        try:
            state = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
            self.mode.set("tune")
            self._update_mode()
            self.dataset.set(state["dataset"])
            self.search_directory = folder
            self.inspected = str(Path(state["dataset"]).resolve())
            self.result = state.get("result")
            self._show_counts(state)
            status = state["status"]
            self.progress.set(100 if status == "completed" else 0)
            self.status.set({"completed":"实验已完成", "audited":"数据已检查", "paused":"可以继续训练",
                             "failed":"需要核对日志"}.get(status, "已读取实验记录"))
            self._append(str(folder))
            if state.get("error"):
                self._append(state["error"])
            self._set_running(False)
        except (OSError, ValueError, KeyError) as err:
            self.form_error.set("读取实验失败。"+str(err))

    def _show_counts(self, state):
        counts = state.get("counts") or {}
        if counts:
            cohorts = "训练 {train} 张    验证 {val} 张    测试 {test} 张".format(**counts)
            method = "{} 折".format(counts["folds"]) if counts["folds"] else "单个训练采集组，使用留出验证"
            self.plan_line.set(cohorts + "    " + method)
            self.grid_hint.set("验证集决定模型、轮数和置信度。合并重训后，锁定模型并评估一次测试集。")

    def _update_mode(self):
        self.form_error.set("")
        tuning = self.mode.get() == "tune"
        if self.dataset.get() in (str(self.experiment_default), str(self.manual_default)):
            self.dataset.set(str(self.experiment_default if tuning else self.manual_default))
        hidden, shown = (self.manual_params, self.grid_params) if tuning else (self.grid_params, self.manual_params)
        hidden.grid_remove()
        shown.grid()
        self.start_button.configure(text="运行实验" if tuning else "开始训练")
        self.stop_button.configure(text="暂停实验" if tuning else "停止训练")
        self.audit_button.configure(state="normal" if tuning else "disabled")
        self.resume_button.configure(state="normal" if not self.running else "disabled")
        if not self.running:
            self.status.set("就绪")

    @staticmethod
    def _spinbox(parent, column, label, variable, minimum, maximum, step=1):
        ttk.Label(parent, text=label).grid(row=0, column=column, sticky="w", padx=(0, 6))
        entry = ttk.Spinbox(
            parent, textvariable=variable, from_=minimum, to=maximum, increment=step, width=5
        )
        entry.grid(row=0, column=column + 1, sticky="w", padx=(0, 12))
        return entry

    def _browse(self):
        selected = filedialog.askopenfilename(
            parent=self,
            title="选择 YOLO 数据集配置",
            initialdir=str(Path(self.dataset.get()).expanduser().parent),
            filetypes=(("YOLO 数据集", ("*.yaml", "*.yml")), ("所有文件", "*.*")),
        )
        if selected:
            self.dataset.set(selected)
            self.form_error.set("")

    def _config_error(self, field, text):
        self.form_error.set(text)
        field.focus_set()

    def _start_shortcut(self, _event):
        self._start()
        return "break"

    def _start(self):
        if self.running:
            return
        data = Path(self.dataset.get().strip().strip('"')).expanduser()
        if data.suffix.lower() not in {".yaml", ".yml"} or not data.is_file():
            self._config_error(self.dataset_entry, "请选择有效的数据集配置文件（.yaml 或 .yml）。")
            return
        if self.mode.get() == "tune":
            self._start_tuning(data.resolve())
            return
        fields = (
            (self.epochs, self.epoch_entry, "轮数", 1, 300, 1),
            (self.batch, self.batch_entry, "批大小", 1, 32, 1),
            (self.imgsz, self.size_entry, "输入尺寸", 320, 1280, 32),
        )
        values = []
        for variable, field, label, minimum, maximum, step in fields:
            try:
                value = int(variable.get().strip())
            except ValueError:
                value = 0
            if not minimum <= value <= maximum or value % step:
                hint = "，且能被 32 整除" if step > 1 else ""
                self._config_error(field, f"{label}须为 {minimum} 至 {maximum} 的整数{hint}。")
                return
            values.append(str(value))
        self._start_tuning(data.resolve(), fixed=values)

    def _start_tuning(self, data, audit=False, fixed=None):
        python = self.training_root / "venv" / "Scripts" / "python.exe"
        tuner = self.training_root / "experiment.py"
        if not python.is_file() or not tuner.is_file():
            self.form_error.set("找不到训练环境或分组实验程序。")
            return
        output = None
        if self.inspected == str(data) and self.search_directory and not fixed:
            output = self.search_directory
        if output is None:
            output = self.training_root / "runs" / f"grouped-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
        command = [str(python), "-B", "-u", str(tuner), "--data", str(data), "--run-dir", str(output)]
        if fixed:
            command.extend(["--fixed", *fixed])
        if audit:
            command.append("--audit-only")
        self.search_directory = output
        self.inspected = str(data)
        self._begin(command, "正在检查数据", str(output))

    def _begin(self, command, initial_status, message):
        self.form_error.set("")
        self.result = None
        self.last_epoch_seen = None
        self.cancel_requested.clear()
        self.progress.set(0)
        self.status.set(initial_status)
        self._set_running(True)
        self._append(message)
        try:
            process = _spawn_trainer(command, self.training_root)
        except OSError as error:
            self._append(f"无法启动训练进程。{error}")
            self.status.set("启动失败，请查看日志")
            self._set_running(False)
            return
        self.process = process
        threading.Thread(target=self._run_worker, args=(process,), daemon=True).start()

    def _set_running(self, running):
        self.running = running
        inputs = (
            self.dataset_entry, self.browse, self.epoch_entry, self.batch_entry,
            self.size_entry, self.start_button, *self.mode_buttons,
        )
        for widget in inputs:
            widget.configure(state="disabled" if running else "normal")
        self.audit_button.configure(state="normal" if not running and self.mode.get()=="tune" else "disabled")
        self.resume_button.configure(state="normal" if not running else "disabled")
        self.stop_button.configure(state="normal" if running else "disabled")
        output_directory = self._output_directory()
        self.folder_button.configure(state="normal" if not running and output_directory.is_dir() else "disabled")
        report = self.search_directory is not None and (self.search_directory / "report.html").is_file()
        self.report_button.configure(state="normal" if report else "disabled")
        if self.on_model is not None:
            self.choose_model.configure(state="disabled" if running else "normal")
            candidate = self.result.get("onnx") if self.result else None
            self.apply_button.configure(
                text="应用推荐模型" if self.search_directory is not None else "应用本次模型",
                state="normal" if not running and candidate and Path(candidate).is_file() else "disabled",
            )

    def _run_worker(self, process):
        try:
            with process.stdout:
                for line in process.stdout:
                    self.events.put(("line", line))
            outcome = ("exit", process.wait())
        except OSError as error:
            self.events.put(("line", f"训练日志读取失败。{error}"))
            outcome = ("exit", process.wait())
        finally:
            self.process = None
        self.events.put(outcome)

    def _poll(self):
        self.poll_id = None
        for _ in range(150):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                self._handle_line(ANSI_CONTROL.sub("", value).strip())
            else:
                self._finished(value)
        if self.close_after_stop and not self.running:
            self.destroy()
        else:
            self.poll_id = self.after(80, self._poll)

    def _handle_line(self, line):
        if not line:
            return
        if line.startswith(RESULT_PREFIX):
            self.result = _read_event(line, RESULT_PREFIX)
            return
        if line.startswith(TUNE_RESULT):
            self.result = _read_event(line, TUNE_RESULT)
            return
        if line.startswith(TUNE_PROGRESS):
            if not self.cancel_requested.is_set():
                event = _read_event(line, TUNE_PROGRESS)
                trial, total = event.get("trial"), event.get("total")
                if isinstance(trial, int) and isinstance(total, int) and 0 <= trial <= total and total > 0:
                    epoch, epochs = event.get("epoch", 0), event.get("epochs", 1)
                    fraction = epoch / epochs if isinstance(epochs, int) and epochs > 0 and isinstance(epoch, int) else 0
                    self.progress.set(100 * (max(0, trial - 1) + min(1, max(0, fraction))) / total)
                    message = event.get("message", "正在寻优")
                    if not epoch:
                        message = self._phase_message(message)
                        self.last_phase = message
                    else:
                        message = getattr(self, "last_phase", message)
                    self.status.set(f"{message} · {epoch}/{epochs} 轮" if epoch else message)
                    if not epoch:
                        self._append(message)
            return
        if line.startswith(PROGRESS_PREFIX):
            if not self.cancel_requested.is_set():
                event = _read_event(line, PROGRESS_PREFIX)
                epoch, total = event.get("epoch"), event.get("epochs")
                if isinstance(epoch, int) and isinstance(total, int) and 0 <= epoch <= total and total > 0:
                    self.progress.set(100 * epoch / total)
                    self.status.set(f"已完成 {epoch} / {total} 轮")
            return
        epoch = EPOCH_LINE.match(line)
        if epoch:
            round_pair = epoch.groups()
            if round_pair == self.last_epoch_seen:
                return
            self.last_epoch_seen = round_pair
            if not self.cancel_requested.is_set():
                self.status.set(f"正在训练第 {round_pair[0]} / {round_pair[1]} 轮")
        if line.startswith("Best checkpoint:") and not self.cancel_requested.is_set():
            self.status.set("正在导出 ONNX")
        self._append(line)

    def _finished(self, code):
        checkpoint = self.result.get("checkpoint") if self.result else None
        onnx = self.result.get("onnx") if self.result else None
        success = code == 0 and all(isinstance(p, str) and Path(p).is_file() for p in (checkpoint, onnx))
        if self.result and self.result.get("counts"):
            self._show_counts(self.result)
        if self.result and self.result.get("status") == "audited" and code == 0:
            self.status.set("数据检查完成，可运行实验")
            self.progress.set(100)
            self._set_running(False)
            return
        if self.cancel_requested.is_set():
            self.result = None
            self.status.set("实验已暂停，可继续运行" if self.search_directory else "训练已停止")
        elif success:
            self.progress.set(100)
            selection = self.result.get("recommended")
            self.status.set(f"寻优完成 · 推荐 {selection}" if selection else "训练与导出完成")
            self._append(f"模型文件 {onnx}")
        else:
            detail = self.result.get("error") if self.result else None
            self.result = None
            self.status.set("实验需要处理，请查看记录" if self.search_directory else "训练或导出失败，请查看日志")
            self._append(f"训练进程退出，返回码 {code}。")
            if detail:
                self._append(detail)
        self._set_running(False)

    def _append(self, message):
        at_bottom = self.log.yview()[1] >= 0.995
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n")
        lines = int(self.log.index("end-1c").split(".")[0])
        if lines > 1200:
            self.log.delete("1.0", f"{lines - 1000}.0")
        self.log.configure(state="disabled")
        if at_bottom:
            self.log.see("end")

    def _output_directory(self):
        directory = self.result.get("run") if self.result else None
        if isinstance(directory, str) and directory:
            return Path(directory)
        return self.search_directory or self.training_root / "runs"

    def _open_report(self):
        if self.search_directory is None:
            return
        try:
            os.startfile(str(self.search_directory / "report.html"))
        except OSError as error:
            messagebox.showerror("无法打开寻优报告", str(error), parent=self)

    def _open_output(self):
        directory = self._output_directory()
        try:
            os.startfile(str(directory))
        except OSError as error:
            messagebox.showerror("无法打开输出目录", str(error), parent=self)

    def _select_model(self):
        selected = filedialog.askopenfilename(
            parent=self,
            title="选择训练生成的 ONNX 模型",
            initialdir=str(self._output_directory()),
            filetypes=(("ONNX 模型", "*.onnx"),),
        )
        if selected:
            self._apply(Path(selected))

    def _apply_result(self):
        candidate = self.result.get("onnx") if self.result else None
        if candidate:
            self._apply(Path(candidate))

    def _apply(self, model):
        selection = self.result.get("recommended") if self.result and str(model) == self.result.get("onnx") else None
        label = f"推荐配置 {selection}" if selection else model.name
        if not messagebox.askyesno(
            "应用识别模型",
            f"将 {label} 用作原版默认识别模型。当前模型将保存备份。确认应用吗？",
            parent=self,
        ):
            return
        try:
            result = self.on_model(model)
        except Exception as error:
            self.status.set("模型应用失败")
            self._append(f"无法应用 {model}。{error}")
            messagebox.showerror("模型应用失败", str(error), parent=self)
            return
        if result is not False:
            self.status.set("已应用，重新打开识别窗口后生效")
            self._append(f"已应用模型 {model}")

    def _stop(self):
        if self.running and not self.cancel_requested.is_set():
            self.status.set("正在停止训练")
            self.stop_button.configure(state="disabled")
            self.cancel_requested.set()
            try:
                if self.search_directory is not None:
                    self.search_directory.mkdir(parents=True, exist_ok=True)
                    (self.search_directory / "cancel.request").touch()
                else:
                    _terminate_owned_worker(self.process)
            except (OSError, subprocess.TimeoutExpired) as error:
                self.cancel_requested.clear()
                self.close_after_stop = False
                self.stop_button.configure(state="normal")
                self.status.set("无法停止训练，请重试")
                self._append(f"停止训练失败。{error}")

    def _close(self):
        if self.running:
            confirmed = messagebox.askyesno("停止训练", "关闭窗口会停止本次训练。确定关闭吗？", parent=self)
            if not confirmed:
                return
            self.close_after_stop = True
            self._stop()
            return
        self.destroy()

    def _destroyed(self, event):
        if event.widget is self:
            if self.poll_id is not None:
                self.after_cancel(self.poll_id)
                self.poll_id = None
            self.cancel_requested.set()
            try:
                if self.running and self.search_directory is not None:
                    self.search_directory.mkdir(parents=True, exist_ok=True)
                    (self.search_directory / "cancel.request").touch()
                else:
                    _terminate_owned_worker(self.process)
            except (OSError, subprocess.TimeoutExpired) as error:
                if sys.stderr is not None:
                    print(f"停止训练失败。{error}", file=sys.stderr)

