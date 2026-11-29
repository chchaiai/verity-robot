"""Build the original executable with only the chess detector and training hooks changed."""
import argparse
import hashlib
import json
import marshal
from pathlib import Path
import sys
from types import CodeType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen_package import CArchive, PYZArchive


TRAIN_MODULE = """
class TrainModelWindow:
    def __init__(self, root):
        from robot.yolo26_training_ui import open_training_window
        from robot.yolo26_integration import apply_candidate
        self.window = open_training_window(root, on_model=apply_candidate)
"""

TRAIN_BUTTON = """
def button_train(self):
    try:
        TrainModelWindow(self.root)
    except Exception as error:
        LOG.exception("打开 YOLO26 训练失败")
        messagebox.showerror("训练界面", str(error), parent=self.root)
"""

MODULES = ("yolo26_detector", "yolo26_integration", "yolo26_training_ui", "camera_devices", "camera_input")


def compile_module(source, filename):
    return marshal.dumps(compile(source, filename, "exec", dont_inherit=True))


def patch_button(original):
    code = marshal.loads(original)
    class_index, = (i for i, child in enumerate(code.co_consts)
                    if isinstance(child, CodeType) and child.co_name == "MainWindow")
    main_class = code.co_consts[class_index]
    method_index, = (i for i, child in enumerate(main_class.co_consts)
                     if isinstance(child, CodeType) and child.co_name == "button_train")
    old = main_class.co_consts[method_index]
    new, = (child for child in compile(TRAIN_BUTTON, old.co_filename, "exec").co_consts
            if isinstance(child, CodeType))
    if (old.co_argcount, old.co_kwonlyargcount, old.co_freevars) != (
            new.co_argcount, new.co_kwonlyargcount, new.co_freevars):
        raise ValueError("Unexpected training-entry signature.")
    methods = list(main_class.co_consts)
    methods[method_index] = new
    constants = list(code.co_consts)
    constants[class_index] = main_class.replace(co_consts=tuple(methods))
    return marshal.dumps(code.replace(co_consts=tuple(constants)))


def build(source, target, expected_sha, smoke_module=None):
    root = Path(__file__).resolve().parent
    old = CArchive(source)
    before = hashlib.sha256(old.data).hexdigest()
    if before != expected_sha:
        raise ValueError("The original executable has changed since inspection.")

    pyz = PYZArchive(old.read("PYZ-00.pyz"))
    main_code = patch_button(old.read("main"))
    detection = pyz.read("robot.window_detection")
    replacements = {
        "robot.window_train": compile_module(TRAIN_MODULE, "robot/window_train.py"),
        "robot.window_detection": compile_module(
            f"import marshal as _yolo26_marshal\n"
            f"exec(_yolo26_marshal.loads({detection!r}), globals(), globals())\n"
            "from robot.yolo26_integration import install_detection as _install_yolo26\n"
            "_install_yolo26(globals())\n"
            "from robot.camera_input import install_camera as _install_camera\n"
            "_install_camera(globals())\n",
            "robot/window_detection.py",
        ),
    }
    additions = {
        "robot." + module: compile_module((root / (module + ".py")).read_text(encoding="utf-8-sig"),
                                          "robot/" + module + ".py")
        for module in MODULES
    }
    if smoke_module is not None:
        additions["robot.yolo26_smoke"] = compile_module(smoke_module.read_text(encoding="utf-8-sig"),
                                                         "robot/yolo26_smoke.py")
        main_code = compile_module(
            "import marshal\n"
            "from robot.yolo26_smoke import run\n"
            f"run(marshal.loads({main_code!r}), globals())\n", "main.py"
        )
    archive = old.build({"main": main_code, "PYZ-00.pyz": pyz.build(replacements, additions)})
    with target.open("xb") as output:
        output.write(archive)

    result = CArchive(target)
    new_pyz = PYZArchive(result.read("PYZ-00.pyz"))
    changed_c = [name for name in old.entries if old.entries[name] != result.entries[name]]
    changed_z = [name for name in pyz.entries if pyz.entries[name] != new_pyz.entries[name]]
    if (changed_c != ["main", "PYZ-00.pyz"] or set(changed_z) != set(replacements)
            or set(new_pyz.entries) - set(pyz.entries) != set(additions)):
        raise RuntimeError("The updated executable changed unexpected archive entries.")
    for name in replacements.keys() | additions.keys():
        if not isinstance(marshal.loads(new_pyz.read(name)), CodeType):
            raise RuntimeError("Expected Python code for " + name)
    return {
        "before": before, "after": hashlib.sha256(result.data).hexdigest(),
        "carchive_updated": changed_c, "python_updated": changed_z, "python_added": list(additions),
        "other_python_entries_preserved": len(pyz.entries) - len(changed_z),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--original-sha256", required=True)
    parser.add_argument("--smoke-module", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.original, arguments.output, arguments.original_sha256, arguments.smoke_module),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
