"""Exercise the application's exact atomic writer in an isolated directory."""
from pathlib import Path
import importlib.util
import json
import marshal
import os
import sys
import tempfile
import types

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from frozen_package import CArchive, PYZArchive


def module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    instance = importlib.util.module_from_spec(spec)
    sys.modules[name] = instance
    spec.loader.exec_module(instance)
    return instance


def main():
    stage, app = map(Path, sys.argv[1:])
    archive = PYZArchive(CArchive(app).read("PYZ-00.pyz"))
    code = marshal.loads(archive.read("robot.calibration_points"))
    atomic = next(item for item in code.co_consts
                  if isinstance(item, types.CodeType) and item.co_name == "atomic_text")
    safe = {"Path":Path, "os":os, "tempfile":tempfile,
            "NamedTemporaryFile":tempfile.NamedTemporaryFile}
    package = types.ModuleType("robot")
    package.__path__ = []
    sys.modules["robot"] = package
    calibration = types.ModuleType("robot.calibration_points")
    calibration.atomic_text = types.FunctionType(atomic, safe)
    sys.modules[calibration.__name__] = calibration
    vacuum = module("robot.vacuum_control",HERE/"vacuum_control.py")
    vacuum.save(stage,dict(vacuum.DEFAULTS,grip_p4=2491,release_p4=1501))
    second = module("robot.vacuum_control",HERE/"vacuum_control.py")
    saved = second.load(stage)
    assert saved == dict(vacuum.DEFAULTS,grip_p4=2491,release_p4=1501)
    try:
        second.save(stage,dict(saved,grip_p3=2501))
    except ValueError:
        assert second.load(stage) == saved
    else:
        raise AssertionError("range validation failed")
    for name in ("chess_board", "pickup_height"):
        dependency = types.ModuleType("robot." + name)
        sys.modules[dependency.__name__] = dependency
        exec(marshal.loads(archive.read(dependency.__name__)), dependency.__dict__)
    transfer = module("robot.chess_transfer", HERE / "chess_transfer.py")
    setup = stage / "contact-store"
    setup.mkdir(exist_ok=True)
    calibration = setup / "piece_top_height.json"
    calibration.write_text(json.dumps({"schema_version":1, "piece_top_z_mm":21}), encoding="utf-8")
    legacy = setup / "xiangqi_pickup_offset.json"
    legacy.write_text(json.dumps({"version":1, "offset_mm":-5.0}), encoding="utf-8")
    store = transfer.Settings(setup)
    assert store.heights() == (16,21)
    original = store.read()
    store.save(dict(original, pick_contact_z=transfer.validate_contact_z(15.5,21)))
    assert transfer.Settings(setup).heights() == (15.5,21)
    assert json.loads(legacy.read_text(encoding="utf-8"))["offset_mm"] == -5
    old=store.read()
    old["slots"]["fixed"][0]["state"]="occupied"
    store.save(old)
    current=transfer.Settings(setup)
    assert current.reserve() == current.reserve() == ("fixed",0,(198.,-200.,55.))
    assert current.read()["slots"]["fixed"][0]["state"] == "occupied"
    print(json.dumps({"restored_after_reload":saved,"invalid_preserved":True,
                      "legacy_contact_mm":16,"saved_contact_mm":15.5,"placement_mm":21,
                      "atomic_settings_round_trip":True}))



if __name__ == "__main__":
    main()
