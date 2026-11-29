"""Find the two rows of nine physical discs in a standard starting position."""
import cv2
import numpy as np

ENDS=np.float32([[0,0],[8,0],[8,9],[0,9]])
ARMY=np.float32([(x,y) for y in (0,9) for x in range(9)]+
                [(x,y) for y in (2,7) for x in (1,7)]+
                [(x,y) for y in (3,6) for x in (0,2,4,6,8)])
def bright_boards(image):
    from robot.snapshot_vision import order_corners
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    size=min(gray.shape)
    kernel=np.ones((max(3,round(size*.021)),)*2,np.uint8)
    seen=[]
    for mask in (cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1],
                 cv2.inRange(gray,max(20,int(np.percentile(gray,60))//2),255)):
        contours,_=cv2.findContours(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:3]:
            hull=cv2.convexHull(contour)
            if not .1*gray.size<cv2.contourArea(hull)<.93*gray.size:continue
            quad=cv2.approxPolyDP(hull,.032*cv2.arcLength(hull,True),True)
            if len(quad)!=4:continue
            corners=order_corners(quad);edges=np.linalg.norm(corners-np.roll(corners,1,axis=0),axis=1)
            if edges.min()<edges.max()*.55 or any(np.max(abs(old-corners))<4 for old in seen):continue
            seen.append(corners)
    return seen

def starting_grids(image):
    factor=min(1.,640/max(image.shape[:2]))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if factor<1:gray=cv2.resize(gray,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
    size=min(gray.shape)
    smooth=cv2.GaussianBlur(gray,(5,5),1.15)
    circles=cv2.HoughCircles(smooth,cv2.HOUGH_GRADIENT,1.15,max(8,size*.027),
              param1=70,param2=17,minRadius=max(4,round(size*.013)),maxRadius=max(9,round(size*.060)))
    if circles is None:return []
    xy=circles[0,:100,:2];rad=circles[0,:100,2]
    if len(xy)<16:return []
    # Test endpoint pairs for a row spanning eight file intervals.
    rows=[]
    weights=np.linspace(0,1,9,dtype=np.float32)
    for i in range(len(xy)-1):
        dist=np.linalg.norm(xy[i+1:]-xy[i],axis=1)
        candidates=np.flatnonzero((dist>size*.33)&(dist<size*1.35)&(dist>12*np.minimum(rad[i],rad[i+1:]))&
                                  (dist<32*np.maximum(rad[i],rad[i+1:])))+i+1
        if not len(candidates):continue
        start=xy[i]
        ends=xy[candidates]
        steps=np.linalg.norm(ends-start,axis=1)/8
        samples=start+(ends-start)[:,None,:]*weights[None,:,None]
        distances=np.square(samples[:,:,None,:]-xy).sum(-1)
        closest=np.sqrt(distances.min(2))/steps[:,None]
        hit=(closest<.28).sum(1)
        score=hit-np.clip(closest,0,.55).sum(1)
        for j in np.flatnonzero(hit>=7):
            rows.append((score[j],i,int(candidates[j]),steps[j]))
    rows.sort(reverse=True)
    selected=[]
    for score,a,b,step in rows:
        ends=xy[[a,b]]
        if any(min(np.linalg.norm(ends-old,axis=1).max(),np.linalg.norm(ends[::-1]-old,axis=1).max())<step*.48 for old in selected):continue
        selected.append(ends)
        if len(selected)==18:break
    grids=[]
    for i,first in enumerate(selected):
        for second in selected[i+1:]:
            u=first[1]-first[0];v=second[1]-second[0]
            dot=float(u@v)/(np.linalg.norm(u)*np.linalg.norm(v))
            if abs(dot)<.85:continue
            side=np.float32([*first,*(second[::-1] if dot>0 else second)])
            if not cv2.isContourConvex(side) or cv2.contourArea(side)<.11*gray.size:continue
            edges=np.linalg.norm(side-np.roll(side,1,axis=0),axis=1)
            if edges.min()<.57*edges.max():continue
            if cv2.contourArea(side,oriented=True)<0:side=side[[1,0,3,2]]
            h=cv2.getPerspectiveTransform(ENDS,side)
            target=cv2.perspectiveTransform(ARMY[None],h)[0]
            unit=np.linalg.norm(side[0]-side[1])/8
            nearest=np.sqrt(np.square(target[:,None,:]-xy).sum(-1).min(1))/unit
            if (nearest<.36).sum()<25:continue
            distances=np.square(target[:,None,:]-xy).sum(-1)
            keep=nearest<.32
            refined,inliers=cv2.findHomography(ARMY[keep],xy[distances.argmin(1)[keep]],cv2.RANSAC,max(2.,unit*.14))
            if refined is not None and int(inliers.sum())>=20:
                side=cv2.perspectiveTransform(ENDS[None],refined)[0]
            grids.append((float(np.clip(nearest,0,.55).mean()),side/factor))
    return [q for _,q in sorted(grids,key=lambda g:g[0])[:2]]

