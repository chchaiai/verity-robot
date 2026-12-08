import hashlib, json, os, sys, traceback
from pathlib import Path
qa = Path(os.environ["XQ_QA"])
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["QA_SOURCE"])
runtime = Path(os.environ["LOCALAPPDATA"])/"VerityRobot/main"
sys.path.append(str(runtime))
dll = os.add_dll_directory(str(runtime))
os.environ["LOCALAPPDATA"] = str(qa / "data")
try:
    from test_carry_trajectory import inspect
    from test_execution_sync import check, transfer_checks
    result=inspect()
    result["software_binary_sha256"]=hashlib.sha256((runtime/"Verity Robot.exe").read_bytes()).hexdigest()
    result["calibration_sha256"]={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in sorted((qa/"main/robot").glob("*.json"))
                                   if f.name != "arm_position_history.json"}
    result["existing_checks"]=check()["checks"]
    result["direct_route_cases"]=list(transfer_checks())
    (qa/"result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),encoding="utf-8")
except Exception:
    (qa/"error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    raise

