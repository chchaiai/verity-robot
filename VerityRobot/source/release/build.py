"""Rebuild the release overlays using the bundled program as a PyInstaller template."""
from argparse import ArgumentParser
from dis import get_instructions
from hashlib import sha256
from pathlib import Path
import marshal
from os import getenv
import sys

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parent / "integration"
sys.path.insert(0, str(INTEGRATION))
from frozen_package import CArchive, PYZArchive
from launcher_navigation import add_version_refresh

MODULES = ("operation_log", "operation_history", "operation_panel", "arm_control", "point_trims", "board_mapping", "full_game", "live_chess", "chess_transfer", "position_setup", "piece_rim",
           "vacuum_control", "game_speech", "pikafish_game", "calibration_history", "version_refresh")
DEFAULT = HERE.parents[1] / "main" / "Verity Robot.exe"
LOCAL_APP_DATA = getenv("LOCALAPPDATA")
if not DEFAULT.is_file() and LOCAL_APP_DATA:
    DEFAULT = Path(LOCAL_APP_DATA) / "VerityRobot" / "main" / "Verity Robot.exe"


def chess_board_geometry(original):
    # The fixture code derives its center from the near edge and the board width.
    code = marshal.loads(original)
    instructions = list(get_instructions(code))
    offset_load, offset_store = next(
        (load, store) for load, store in zip(instructions, instructions[1:])
        if store.opname == "STORE_NAME" and store.argval == "TRANSFORM_X_CHESS"
    )
    width = next(
        load.argval for load, store in zip(instructions, instructions[1:])
        if store.opname == "STORE_NAME" and store.argval == "WIDTH_CHESS"
    )
    near_edge = 250.0 - width / 2
    if offset_load.opname != "LOAD_CONST" or offset_load.argval not in (110.0, near_edge):
        raise ValueError(f"Unexpected fixture geometry at {offset_store.offset}")
    if offset_load.argval == near_edge:
        return original
    if sum(i.opname == "LOAD_CONST" and i.arg == offset_load.arg for i in instructions) != 1:
        raise ValueError("Fixture offset shares a constant with another setting")
    constants = list(code.co_consts)
    constants[offset_load.arg] = near_edge
    return marshal.dumps(code.replace(co_consts=tuple(constants)))


def main():
    if sys.version_info[:2] != (3,9) or sys.platform != "win32":
        raise SystemExit("Use Windows CPython 3.9 x64 to match the bundled bytecode.")
    parser = ArgumentParser()
    parser.add_argument("--template",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a new output path.")
    template = CArchive(args.template)
    embedded = PYZArchive(template.read("PYZ-00.pyz"))
    replacements, additions = {}, {}
    sources = [HERE / f"{name}.py" for name in MODULES] + [INTEGRATION / "camera_input.py"]
    for src in sources:
        code = marshal.dumps(compile(src.read_text(encoding="utf-8-sig"), "robot/" + src.name,
                                     "exec", dont_inherit=True))
        key = "robot." + src.stem
        if key not in embedded.entries:
            additions[key] = code
        elif marshal.loads(embedded.read(key)) != marshal.loads(code):
            replacements[key] = code
    geometry_key = "robot.chess_board"
    geometry = embedded.read(geometry_key)
    updated_geometry = chess_board_geometry(geometry)
    if updated_geometry != geometry:
        replacements[geometry_key] = updated_geometry
    removed = embedded.entries.pop("robot.palm_weights", None)
    # Reuse the verified binary byte for byte when the overlays are unedited.
    changes = {}
    if replacements or additions or removed is not None:
        changes["PYZ-00.pyz"] = embedded.build(replacements, additions)
    main_code = add_version_refresh(template.read("main"))
    if marshal.loads(main_code) != marshal.loads(template.read("main")):
        changes["main"] = main_code
    content = template.build(changes) if changes else template.data
    with args.output.open("xb") as file:
        file.write(content)
    readback = CArchive(args.output)
    archived = PYZArchive(readback.read("PYZ-00.pyz"))
    assert "robot.palm_weights" not in archived.entries
    assert all(archived.read(key) == code for key, code in {**replacements, **additions}.items())
    assert marshal.loads(readback.read("main")) == marshal.loads(main_code)
    print(sha256(readback.data).hexdigest())


if __name__ == "__main__":
    main()

