import json,sys
from pathlib import Path
from time import monotonic
sys.path.insert(0,sys.argv[1])
from camera_input import backend_name,camera_choices,start_camera,read_clear_frame
import cv2

out=Path(sys.argv[2])
out.mkdir(exist_ok=False)
selected=next((c for c in camera_choices().values() if c.name=="LRCP G480P" and not c.virtual),None)
if selected is None:
    raise RuntimeError("没有找到外接相机")
deadline=monotonic()+16.0
def cancelled():
    return monotonic()>deadline
capture,route,first=start_camera(selected,cancelled)
frames=[]
try:
    due=monotonic()+0.3
    while len(frames)<12 and not cancelled():
        frame,_=read_clear_frame(capture,cancelled,.7)
        if frame is None or monotonic()<due:
            continue
        name=f"live-{len(frames)+1:02d}.png"
        cv2.imencode(".png",frame)[1].tofile(out/name)
        frames.append({"name":name,"shape":list(frame.shape)})
        due=monotonic()+.48
finally:
    capture.release()
report={"name":selected.name,"backend":backend_name(route.backend),"index":route.index,
        "frames":frames}
(out/"capture.json").write_text(json.dumps(report,indent=2),encoding="utf8")
print(json.dumps(report,ensure_ascii=False),flush=True)

