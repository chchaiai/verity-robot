"""Keep the launcher callbacks while hiding two entries in its root window."""

import marshal
from types import CodeType


VISIBILITY = """
def window(self):
    from marshal import loads
    from types import FunctionType

    def create_root():
        root = Tk()

        def arrange():
            buttons = sorted(root.grid_slaves(column=0),key=lambda button:int(button.grid_info()["row"]))
            hidden = ("一键生成数据集","下棋&抓取")
            row = 0
            for button in buttons:
                if button.cget("text") in hidden:
                    button.grid_remove()
                else:
                    button.grid_configure(row=row)
                    row += 1

        # The inherited launcher schedules its capture entry when Tk is idle.
        root.after_idle(lambda:root.after_idle(arrange))
        return root

    return FunctionType(loads({original}),dict(globals(),Tk=create_root))(self)
"""


def compact_navigation(data):
    launcher = marshal.loads(data)
    class_index, = (i for i,code in enumerate(launcher.co_consts)
                    if isinstance(code,CodeType) and code.co_name=="MainWindow")
    launcher_class = launcher.co_consts[class_index]
    method_index, = (i for i,code in enumerate(launcher_class.co_consts)
                     if isinstance(code,CodeType) and code.co_name=="window")
    original = launcher_class.co_consts[method_index]
    if original.co_argcount != 1 or original.co_freevars:
        raise ValueError("Unexpected navigation method.")
    compiled = compile(VISIBILITY.format(original=repr(marshal.dumps(original))),
                       original.co_filename,"exec",dont_inherit=True)
    replacement, = (code for code in compiled.co_consts if isinstance(code,CodeType))
    methods = list(launcher_class.co_consts)
    methods[method_index] = replacement
    classes = list(launcher.co_consts)
    classes[class_index] = launcher_class.replace(co_consts=tuple(methods))
    return marshal.dumps(launcher.replace(co_consts=tuple(classes)))


def add_version_refresh(data):
    launcher = marshal.loads(data)
    class_index, = (i for i, code in enumerate(launcher.co_consts)
                    if isinstance(code, CodeType) and code.co_name == "MainWindow")
    cls = launcher.co_consts[class_index]
    index, = (i for i, code in enumerate(cls.co_consts)
              if isinstance(code, CodeType) and code.co_name == "window")
    old = cls.co_consts[index]
    if "robot.version_refresh" in old.co_names:
        old, = (marshal.loads(value[1:]) for value in old.co_consts
                if isinstance(value, bytes) and value.startswith(b"V"))
    source = f"""
def window(self):
    from marshal import loads
    from types import FunctionType
    from robot.version_refresh import install

    def create_root():
        root = Tk()
        install(root,self)
        return root

    return FunctionType(loads({b'V'+marshal.dumps(old)!r}[1:]),dict(globals(),Tk=create_root))(self)
"""
    replacement, = (code for code in compile(source,old.co_filename,"exec").co_consts
                    if isinstance(code,CodeType))
    methods = list(cls.co_consts)
    methods[index] = replacement
    members = list(launcher.co_consts)
    members[class_index] = cls.replace(co_consts=tuple(methods))
    return marshal.dumps(launcher.replace(co_consts=tuple(members)))

