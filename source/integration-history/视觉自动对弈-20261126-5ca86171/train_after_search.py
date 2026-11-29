"""Train a full run with the winning input size and effective batch from the pilot."""
from hashlib import sha256
import json,os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep


pilot, final, data, project = map(Path, sys.argv[1:])
result_file=pilot/"tuning-result.json"
deadline=monotonic()+42*60
while monotonic()<deadline:
    try:
        pilot_result=json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError):
        pass
    else:
        state=pilot_result["status"]
        if state=="completed":
            break
        if state in ("cancelled","failed"):
            raise SystemExit("Pilot ended in "+state)
    sleep(4)
else:
    raise SystemExit("Timed out waiting for the tuning trials")
winner=next((row for row in pilot_result["trials"] if row["id"]==pilot_result.get("recommended")),None)
if winner is None or winner["state"]!="ok":
    raise SystemExit("No pilot training trial was successful.")
print(json.dumps({
    "pilot":winner["id"],"batch":winner["effective_batch"],"imgsz":winner["imgsz"],
    "initial_sha256":pilot_result["initial_sha256"],"data_sha256":pilot_result["data_sha256"],
    "maximum_epochs":36,"patience":8,
}),flush=True)
subprocess.run([sys.executable,"-B","-u","-X","utf8",str(project/"tune_chess.py"),"--data",str(data),
                "--run-dir",str(final),"--epochs","36","--batches",str(winner["effective_batch"]),
                "--sizes",str(winner["imgsz"]),"--patience","8"],cwd=project,check=True)
new=json.loads((final/"tuning-result.json").read_text(encoding="utf8"))
if any(new[k]!=pilot_result[k] for k in ("initial_sha256","data_sha256","seed")):
    raise RuntimeError("The training split or initial model changed between stages.")

