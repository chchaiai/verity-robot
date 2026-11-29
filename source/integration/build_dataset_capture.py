"""Add the dataset capture entry to the installed Python 3.9 launcher."""

import argparse
from hashlib import sha256
import json
import marshal
from pathlib import Path
import sys
from types import CodeType

from frozen_package import CArchive, PYZArchive


WINDOW = """
def window(self):
    from marshal import loads
    from types import FunctionType

    def create_root():
        root = Tk()

        def open_capture():
            try:
                from robot.dataset_capture import open_dataset_capture
                open_dataset_capture(root)
            except Exception as error:
                LOG.exception("打开数据集采集失败")
                messagebox.showerror("数据集采集", str(error), parent=root)

        def add_capture_button():
            Button(root, text="数据集采集", command=open_capture).grid(
                row=root.grid_size()[1], column=0, ipadx=60, ipady=15, padx=20, pady=20, sticky=("e", "w")
            )

        root.after_idle(add_capture_button)
        return root

    scope = dict(globals(), Tk=create_root)
    return FunctionType(loads({original}), scope)(self)
"""


def launcher_with_capture(content):
    launcher = marshal.loads(content)
    class_index, = (index for index, code in enumerate(launcher.co_consts)
                    if isinstance(code, CodeType) and code.co_name == "MainWindow")
    main_window = launcher.co_consts[class_index]
    method_index, = (index for index, code in enumerate(main_window.co_consts)
                     if isinstance(code, CodeType) and code.co_name == "window")
    original = main_window.co_consts[method_index]
    if original.co_argcount != 1 or original.co_freevars or "Tk" not in original.co_names:
        raise ValueError("The installed launcher layout does not match the capture hook.")
    outer = compile(WINDOW.format(original=repr(marshal.dumps(original))),
                    original.co_filename, "exec", dont_inherit=True)
    wrapper, = (code for code in outer.co_consts if isinstance(code, CodeType))
    methods = list(main_window.co_consts)
    methods[method_index] = wrapper
    constants = list(launcher.co_consts)
    constants[class_index] = main_window.replace(co_consts=tuple(methods))
    return marshal.dumps(launcher.replace(co_consts=tuple(constants)))


def build(original, candidate, module_file, expected_sha):
    old = CArchive(original)
    if sha256(old.data).hexdigest() != expected_sha.lower():
        raise ValueError("The installed executable changed after it was inspected.")
    old_pyz = PYZArchive(old.read("PYZ-00.pyz"))
    module = "robot.dataset_capture"
    capture = marshal.dumps(compile(module_file.read_text(encoding="utf-8-sig"),
                                    "robot/dataset_capture.py", "exec", dont_inherit=True))
    changes = {
        "main": launcher_with_capture(old.read("main")),
        "PYZ-00.pyz": old_pyz.build({}, {module: capture}),
    }
    with candidate.open("xb") as destination:
        destination.write(old.build(changes))

    new = CArchive(candidate)
    new_pyz = PYZArchive(new.read("PYZ-00.pyz"))
    changed = [name for name in old.entries if old.entries[name] != new.entries[name]]
    if set(changed) != set(changes) or set(new_pyz.entries) - set(old_pyz.entries) != {module}:
        raise RuntimeError("Unexpected changes to the application package.")
    if any(new_pyz.entries.get(name) != value for name, value in old_pyz.entries.items()):
        raise RuntimeError("An existing application module was altered.")
    if new_pyz.read(module) != capture:
        raise RuntimeError("Archived camera capture source mismatch.")
    return {"before": expected_sha.lower(), "after": sha256(new.data).hexdigest(),
            "launcher_method": "MainWindow.window", "added": module, "archive_changed": changed,
            "existing_modules_preserved": len(old_pyz.entries)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("module", type=Path)
    parser.add_argument("expected_sha")
    args = parser.parse_args()
    print(json.dumps(build(args.original, args.candidate, args.module, args.expected_sha), ensure_ascii=False))


if __name__ == "__main__":
    main()

