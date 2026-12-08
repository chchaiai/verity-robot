"""Restart the desktop application from its installed executable."""
import os
from pathlib import Path
import subprocess
import sys
from tkinter import Button, messagebox


def install(root, launcher):
    from robot.operation_log import attach
    attach(root)

    def remove_sample_button():
        for button in root.grid_slaves(column=0):
            if isinstance(button, Button) and button.cget("text") == "制作样本":
                button.destroy()
                break

    root.after_idle(remove_sample_button)

    def refresh():
        if button["state"] == "disabled":
            return
        detector_root = launcher.detector_root
        detector = getattr(detector_root, "_verity_detector", None)
        if detector_root is not None and detector_root.winfo_exists():
            if detector is None or detector.board_job or detector.board_config_busy:
                messagebox.showinfo("刷新版本", "请先结束对局或等待当前操作完成。", parent=root)
                return
        else:
            detector = None
        controller = launcher.controller
        if controller is not None and controller.thread_open_flag:
            if (controller.action_lock.locked() or controller.motion_pending()
                    or controller.stop_pending.is_set() or controller.point_ready
                    or getattr(controller, "_vacuum_output", None) is not None
                    or getattr(controller, "_chess_path", None) is not None):
                messagebox.showinfo("刷新版本", "请等待机械臂停稳并结束正在执行的操作。", parent=root)
                return
        if any(child.winfo_viewable() for child in root.winfo_children()
               if child.winfo_class() == "Toplevel"
               and child not in (detector_root, getattr(controller, "root", None))):
            messagebox.showinfo("刷新版本", "请先关闭正在使用的工具窗口。", parent=root)
            return
        executable = Path(sys.executable)
        if not getattr(sys, "frozen", False) or not executable.is_file():
            messagebox.showerror("刷新版本", "找不到已安装的 Verity Robot 程序。", parent=root)
            return
        button.configure(state="disabled")
        try:
            if detector is not None:
                detector.close()
            launcher.close()
        except Exception as error:
            button.configure(state="normal")
            messagebox.showerror("刷新版本", str(error), parent=root)
            return
        environment = os.environ.copy()
        environment.pop("_MEIPASS2", None)
        environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        try:
            subprocess.Popen([str(executable)], cwd=str(executable.parent), env=environment)
        except OSError as error:
            messagebox.showerror("刷新版本", f"无法重新打开 Verity Robot。\n{error}")

    button = Button(root, text="刷新版本", command=refresh)
    button.grid(row=10, column=0, ipadx=60, ipady=15, padx=20, pady=20, sticky="ew")
    root.bind("<<VerityRefreshVersion>>", lambda _: refresh(), add="+")
