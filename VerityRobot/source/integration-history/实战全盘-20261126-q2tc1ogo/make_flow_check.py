"""Adapt the existing simulated-arm, native-window regression to the owner-photo frames."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
src=here.parent/"确认棋局-20261126-b7284e31/verify.py"
code=src.read_text(encoding="utf8")
def replace(before,after):
    global code
    assert code.count(before)==1,before
    code=code.replace(before,after)
replace('    def read():\n        sleep(.023)\n        return images[camera.state].copy()', '''    tick=[0]
    def read():
        sleep(.028)
        frame=images[camera.state].copy()
        tick[0]+=1
        frame[0,0]=tick[0]%254
        return frame''')
# Equality tests observe the frame except the changing replay counter outside the board.
replace('scene=np.full((480,640,3),185,dtype=np.uint8)','scene=np.full((560,720,3),185,dtype=np.uint8)')
replace('scene[22:450,104:532]=cv2.resize(pixels,(428,428))','scene[22:534,104:616]=pixels')
replace('return round(104 + sx*427/(WARP_SIZE-1)), round(22 + sy*427/(WARP_SIZE-1))','return round(104 + sx), round(22 + sy)')
code=code.replace('np.array_equal(window.board_feed.latest[1],images["opening"])','np.array_equal(window.board_feed.latest[1][1:],images["opening"][1:])')
replace('    root=tk.Tk()', '''    from robot.game_read import GameReader
    real_read=GameReader.read
    verified={"opening":0,"red":0,"black":0}
    def traced(self, photos, points, previous=None, expected=None, plays=()):
        result=real_read(self,photos,points,previous,expected,plays)
        phase="opening" if previous is None else "red" if expected is None else "black"
        if result[0] is not None:verified[phase]+=1
        print("MODEL "+json.dumps([phase,result]),flush=True)
        return result
    GameReader.read=traced
    root=tk.Tk()''')
code=code.replace('if os.environ["STABLE_VARIANT"]=="desktop":','if False:')
replace('    images["lifted"]=lifted','''    # Use the vacant source after the photo edit; retain the untouched destination.
    lifted=images["opening"].copy()
    x,y=display((0,3))
    lifted[y-21:y+22,x-24:x+25]=images["red"][y-21:y+22,x-24:x+25]
    images["lifted"]=lifted''')
replace('    return dict(photo=str(real)', '''    assert all(verified.values()), verified
    return dict(model_accepts=verified,photo=str(real)''')
replace('wait(lambda:panel.game.phase=="red" or panel.game.phase=="error",28)','wait(lambda:panel.game.phase=="red" or panel.game.phase=="error",40)')
replace('    camera.state="lifted"', '''    view=window.board_reference
    geom=view.snapshot(images["opening"]);lift=view.snapshot(images["lifted"]);land=view.snapshot(images["red"])
    for label,img in (("lift",lift),("land",land)):
        changes=sorted(view.differences(geom,img).items(), key=lambda kv:-kv[1])[:4]
        print("GEOMETRY "+json.dumps([label,changes,str(view.find(img,(0,3),min_support=.47))]),flush=True)
    camera.state="lifted"''')
# Error messages are emitted in UTF-8 JSON for review after the native application exits.
replace('    traceback.print_exc()', '    print("ERROR "+json.dumps(traceback.format_exc()),flush=True)')
(here/"verify_flow.py").write_text(code,encoding="utf8")

