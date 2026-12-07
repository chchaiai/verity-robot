"""Build against the verified E6 runtime and compare all archive entries."""
from pathlib import Path
import hashlib
import marshal
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"integration"))
from frozen_package import CArchive, PYZArchive

BASE="cfa405047b9221e7d5c5bdf6bcaf19e63cde0beb248777d7380df3362593c4f6"

def build(exe,out):
    original=CArchive(exe)
    if hashlib.sha256(original.data).hexdigest()!=BASE:
        raise ValueError("Unexpected installed version")
    archive=PYZArchive(original.read("PYZ-00.pyz"))
    changes={}
    for name in ("vacuum_control","live_chess","full_game","arm_control"):
        source=(HERE/(name+".py")).read_text(encoding="utf-8-sig")
        changes["robot."+name]=marshal.dumps(compile(source,"robot/"+name+".py","exec",dont_inherit=True))
    updated=archive.build({k:v for k,v in changes.items() if k in archive.entries},
                          {k:v for k,v in changes.items() if k not in archive.entries})
    target=out/"Verity Robot.exe"
    target.write_bytes(original.build({"PYZ-00.pyz":updated}))
    candidate=CArchive(target)
    assert {k for k in original.entries if original.entries[k]!=candidate.entries[k]}=={"PYZ-00.pyz"}
    actual=PYZArchive(candidate.read("PYZ-00.pyz"))
    assert actual.entries.keys()==archive.entries.keys()|changes.keys()
    assert all(actual.read(k)==v for k,v in changes.items())
    assert all(actual.entries[k]==v for k,v in archive.entries.items() if k not in changes)
    for name in ("control_acceptance","verify"):
        source=(HERE/(name+".py")).read_text(encoding="utf-8-sig")
        (out/(name+".exe")).write_bytes(candidate.build({"main":marshal.dumps(compile(source,name+".py","exec"))}))

if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))

