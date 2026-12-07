"""Bind the replay evidence to the two release candidates by SHA-256."""
import hashlib,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
scratch=Path(sys.argv[1])
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def evidence(variant,which):
    lines=(scratch/(variant+"-"+which+".stdout")).read_text(encoding="utf-8-sig").splitlines()
    matches=[json.loads(line[3:]) for line in lines if line.startswith("QA ")]
    if len(matches)!=1:raise RuntimeError((variant,which))
    return matches[0]
def write(file,data):
    (here/file).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
result={}
for variant in ("desktop","fixed"):
    flow=evidence(variant,"flow")
    flow["legacy_preview_detector_calls"]=flow.pop("piece_model_calls")
    probe=evidence(variant,"probe")
    assert all(flow["model_accepts"].values()) and not flow["physically_moved"]
    assert all(flow[k] for k in ("idle_preserved","shifted_board_blocks","hand_before_move_blocks","recheck_did_not_repeat_motion","black_committed_only_after_visual_check","hand_during_simulated_motion_paused"))
    assert probe["all90"] and all(probe[k] for k in ("wrong_black_piece_blocked","missing_advisor_blocked","duplicate_blocked"))
    result[variant]=dict(sha256=sha(scratch/(variant+".exe")),flow=flow,probe=probe)
data=evidence("desktop","dataset")
assert data["frames"]==135 and data["labelled"]==70 and data["sequence_all90"]
write("本人验证集回放.json",data)
result["validation"]={k:v for k,v in data.items() if k!="per_frame"}
result["assets_sha256"]={}
for dirname,filenames in (("board90-disc-399ec57e",("occupied.onnx","glyphs.npz")),("board90-4c612b77",("board90.onnx","references.npz","owner-yolo.onnx"))):
    for filename in filenames:
        source=here.parents[1]/"runs"/dirname/filename
        result["assets_sha256"][filename]=sha(source)
result["scope"]="Owner validation capture group and owner-photo derived replay moves. Session input is the existing preview camera. Packaged app, UI, hand monitor and move checks exercised with simulated arm. No training or physical motion."
write("验收.json",result)

