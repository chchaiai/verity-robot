"""Capture three new images from the external board camera for read-only acceptance."""
from pathlib import Path
import os,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from camera_input import camera_choices,start_camera
import cv2
stage=Path(sys.argv[1])/"live";stage.mkdir(exist_ok=True)
device=next(x for x in camera_choices().values() if "lrcp" in x.name.lower())
cap,route,frame=start_camera(device,lambda:False)
try:
    for i in range(3):
        for _ in range(4):
            ok,frame=cap.read()
            if not ok:raise RuntimeError("相机取帧失败")
        cv2.imencode(".png",frame)[1].tofile(stage/(str(i)+".png"))
finally:cap.release()
print(device.name,frame.shape,route)

