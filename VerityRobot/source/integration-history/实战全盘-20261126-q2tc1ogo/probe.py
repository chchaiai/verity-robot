from pathlib import Path
import json,os,sys,traceback
out=Path(os.environ["GAME_QA_DIR"])
variant=os.environ["GAME_QA_VARIANT"]
try:
    import cv2,numpy as np
    from robot.game_read import GameReader
    from robot.game_board import CORNERS,read_image
    from robot.game_temporal import burst
    data=json.loads((out/"frames.json").read_text(encoding="utf8"))
    reader=GameReader()
    frames=[read_image(p) for p in data["validation"].values()]
    cv2.setNumThreads(2);cv2.setRNGSeed(137)
    result=burst(reader.model,frames,None,True)[1]
    # The recorded three-frame validation window was previously automatically confirmed.
    details=[(reader.model.assess(i)["status"]) for i in frames]
    baseline=np.float32([[31.9375,31.9375],[479.0625,31.9375],[479.0625,479.0625],[31.9375,479.0625]])
    def changed(im):
        items=[]
        for k in range(3):
            item=im.copy(); item[0,0]=k;items.append(item)
        return items
    logs=[]
    prev=None
    for name in ("opening","red","black"):
        frame=read_image(out/("replay-"+name+".png"))
        expected=data["truth"].copy()
        if name!="opening":expected[36]=expected[27];expected[27]=0
        if name=="black":expected[69]=expected[88];expected[88]=0
        images=changed(frame)
        move=name=="red"
        answer,why=reader.read(images,baseline,prev,None if move else expected,[((0,3),(0,4))] if move else ())
        rec=reader.model.assess(frame,points=baseline)
        logs.append([name,answer,why,rec["status"],[i for i,(a,b) in enumerate(zip(rec["cells"] or [],expected)) if a!=b],rec.get("unknown",[]),rec.get("uncertain",[])])
        prev=expected
    assert all(row[1] is not None and not row[4] and not row[5] for row in logs),logs
    occluded=read_image(out/"replay-opening.png")
    # Move the red advisor off its opening point. A prefilled standard board must not pass.
    def xy(j):
        return round(31.9375+(j%9)*447.125/8),round(31.9375+(j//9)*447.125/9)
    x,y=xy(3);bx,by=xy(12)
    occluded[y-24:y+25,x-27:x+28]=occluded[by-24:by+25,bx-27:bx+28]
    missing=reader.read(changed(occluded),baseline,expected=data["truth"])
    assert missing[0] is None,missing
    repeated=reader.read([frame,frame,frame],baseline,expected=prev)
    assert repeated[0] is None
    wrong=read_image(out/"replay-black.png")
    # Replace the moved black horse with the face of a photographed black cannon.
    dx,dy=xy(69);sx,sy=xy(64)
    wrong[dy-22:dy+23,dx-22:dx+23]=wrong[sy-22:sy+23,sx-22:sx+23]
    before_black=prev.copy();before_black[88]=before_black[69];before_black[69]=0
    obs=reader.model.observe(wrong,points=baseline)
    visual=reader.model.decide(obs,game=False)
    local=reader.model.local_posterior(wrong,baseline,[69])[0]
    print("BLACK_FACE "+json.dumps([visual["cells"][69],visual["point_confidence"][69],int(local.argmax()),float(local.max())]),flush=True)
    mismatch=reader.read(changed(wrong),baseline,previous=before_black,expected=prev)
    assert mismatch[0] is None,mismatch
    record=dict(validation_status=result["status"],all90=result["cells"]==data["truth"],uncertain=result.get("uncertain"),runtime=sys.version,
                simulations=logs,duplicate_blocked=True,missing_advisor_blocked=True,wrong_black_piece_blocked=True,individual=details)
    print("QA "+json.dumps(record),flush=True)
except BaseException:
    traceback.print_exc()
    os._exit(2)
os._exit(0)

