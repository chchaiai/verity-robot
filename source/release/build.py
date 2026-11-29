"""Rebuild the release overlays using the bundled program as a PyInstaller template."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import marshal
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"integration"))
from frozen_package import CArchive, PYZArchive

MODULES = ("full_game","live_chess","chess_transfer","position_setup","piece_rim","vacuum_control","pikafish_game")
DEFAULT = HERE.parents[1] / "main" / "Verity Robot.exe"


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
    replacements = {}
    for name in MODULES:
        src = HERE / f"{name}.py"
        code = marshal.dumps(compile(src.read_text(encoding="utf-8-sig"),"robot/"+src.name,
                                     "exec",dont_inherit=True))
        key = "robot."+name
        if marshal.loads(embedded.read(key)) != marshal.loads(code):
            replacements[key] = code
    # Reuse the verified binary byte for byte when the overlays are unedited.
    content = template.build({"PYZ-00.pyz":embedded.build(replacements,{})}) if replacements else template.data
    with args.output.open("xb") as file:
        file.write(content)
    readback = CArchive(args.output)
    archived = PYZArchive(readback.read("PYZ-00.pyz"))
    assert all(archived.read(k)==v for k,v in replacements.items())
    print(sha256(readback.data).hexdigest())


if __name__ == "__main__":
    main()

