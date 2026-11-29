"""Register difficult crops from visually checked piece centres, then fit their rims."""
import json, sys
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from camera_labels import EXPECTED, image, to_yolo, bounds_on_frame, write_preview
from snapshot_vision import grid_point, find_disc, rectify, transform_points, CIRCLE_X, CIRCLE_Y, SQUARE_SIZE

root,source=sys.argv[1:]
root=Path(root); source=Path(source)
anchor={
1:"a6 180 138;c6 262 88;e6 330 64;b7 260 153;a9 279 248;b9 319 220;c9 353 192;a3 121 50;c3 190 16",
2:"a6 133 137;c6 212 92;e6 281 59;g6 333 34;b7 204 148;a9 224 243;b9 261 213;c9 301 181;d9 345 153;a3 76 63;c3 140 31",
3:"a6 76 151;c6 170 105;e6 250 68;g6 313 34;b7 157 165;a9 204 243;b9 243 206;c9 289 172;d9 329 138;a3 30 75;c3 105 40;e3 179 7",
4:"a6 25 100;c6 124 58;e6 213 24;b7 99 114;a9 75 209;b9 121 185;c9 177 153;d9 230 128;e9 282 104;f9 325 86;g9 366 67",
6:"a6 35 84;c6 129 71;e6 219 65;g6 293 55;i6 364 48;b7 91 117;h7 350 83;a9 48 198;b9 98 190;c9 145 184;d9 190 174;e9 240 168;f9 289 156;g9 332 151;h9 368 144",
7:"c6 72 70;e6 156 66;g6 227 60;i6 299 54;b7 31 114;h7 277 86;b9 31 181;c9 84 165;d9 132 160;e9 183 155;f9 219 148;g9 259 143;h9 297 138;i9 326 129",
8:"c6 70 73;e6 149 66;g6 222 57;i6 290 56;b7 29 116;h7 273 88;b9 26 177;c9 76 170;d9 127 164;e9 177 156;f9 215 149;g9 257 143;h9 296 139;i9 334 132",
9:"c6 62 68;e6 145 59;g6 212 48;i6 286 38;b7 22 111;h7 269 70;b9 27 171;c9 74 158;d9 121 153;e9 167 145;f9 210 136;g9 252 132;h9 286 122;i9 320 112",
10:"c6 80 68;e6 162 57;g6 244 50;i6 313 39;b7 45 108;h7 296 68;b9 40 182;c9 94 168;d9 142 161;e9 189 154;f9 235 146;g9 276 137;h9 316 129;i9 350 120",
11:"c6 49 86;e6 130 79;g6 202 70;i6 272 62;b7 15 114;h7 250 95;c9 51 176;d9 95 175;e9 143 165;f9 184 160;g9 225 158;h9 262 151;i9 295 143",
28:"a0 83 15;d0 185 9;g0 298 7;b2 119 73;h2 366 73;a3 76 110;c3 154 107;e3 245 107;g3 328 106;a6 69 223;c6 158 224;e6 250 220;g6 340 218;b7 114 264",
35:"a3 67 37;c3 134 34;e3 203 27;g3 273 25;i3 329 17;a6 69 126;c6 142 118;e6 212 114;g6 283 103;i6 346 97;b7 106 153;h7 326 136;a9 71 213;c9 146 206;e9 218 204;g9 295 197",
36:"a3 62 20;c3 135 9;e3 218 8;g3 299 4;a6 68 132;c6 151 126;e6 233 117;g6 316 105;b7 113 165;a9 77 242;c9 157 235;e9 239 228;g9 320 222;h9 360 221",
37:"a3 89 55;c3 162 51;e3 239 43;g3 326 40;a6 87 157;c6 164 157;e6 244 151;g6 328 149;b7 123 193;a9 88 254;c9 164 254;e9 246 252;g9 329 254;h9 366 252",
38:"a3 7 66;c3 84 63;e3 153 56;g3 225 54;i3 284 49;b2 42 40;a6 13 164;c6 85 161;e6 155 153;g6 232 151;i6 301 145;b7 50 197;h7 276 177;a9 15 263;c9 94 258;e9 171 251;g9 242 246;i9 312 241",
130:"a3 62 81;c3 125 77;e3 189 76;g3 250 72;i3 298 73;a6 60 155;c6 124 156;e6 187 152;g6 252 149;i6 312 148;b7 94 190;h7 287 181;a9 63 245;c9 125 242;e9 190 235;g9 254 230;i9 315 225",
131:"a0 126 51;c0 191 58;e0 259 62;g0 325 72;b2 157 119;a3 120 145;c3 190 146;e3 262 156;g3 331 160;a6 111 249;c6 184 251;e6 255 257;g6 324 263",
132:"a0 71 57;c0 153 64;e0 234 62;g0 323 61;b2 107 150;a3 70 185;c3 154 184;e3 239 183;g3 322 188",
137:"a0 59 6;c0 137 5;e0 218 4;g0 300 4;b2 97 63;h2 342 64;a3 60 96;c3 137 96;e3 221 96;g3 307 96;i3 366 99;a6 49 213;c6 136 212;e6 229 212;g6 316 209;b7 96 254;h7 360 248",
151:"a0 61 42;c0 119 45;e0 181 45;g0 243 41;i0 294 44;a3 71 110;c3 124 112;e3 183 113;g3 243 116;i3 292 118;a6 69 190;c6 127 188;e6 187 190;g6 251 185;i6 310 187;b7 99 224;h7 287 223;a9 66 276;c9 128 274;e9 188 270;g9 251 268;i9 315 261",
152:"a3 61 69;c3 121 73;e3 185 77;g3 245 73;i3 302 73;b2 86 48;h2 272 49;a6 56 160;c6 119 159;e6 184 159;g6 250 154;i6 310 157;b7 88 194;h7 288 185;a9 49 249;c9 116 247;e9 188 243;g9 252 242;i9 313 240",
}

audit=json.loads((root/"labels-final"/"annotation-audit.json").read_text(encoding="utf8"))
destination=root/"manual-label-review-v2"
(destination/"labels").mkdir(parents=True,exist_ok=False)
MANUAL_RADIUS=SQUARE_SIZE*0.45
result=[]
for number,marks in anchor.items():
    row=audit["frames"][number-1].copy()
    assert row["status"] != "verified"
    frame=image(source/row["image"])
    scale=min(374/frame.shape[1],293/frame.shape[0])
    points={}
    for mark in marks.split(";"):
        symbol,x,y=mark.split()
        points[ord(symbol[0])-97,int(symbol[1])]=(float(x)/scale,float(y)/scale)
    nominal=np.float32([grid_point(sq) for sq in points])
    centers=np.float32(list(points.values()))
    matrix,keep=cv2.findHomography(nominal,centers,cv2.RANSAC,6.8/scale,maxIters=1500)
    if matrix is None or keep.sum()<6:
        print(number,"weak",flush=True)
        continue
    fitted=transform_points(matrix,nominal)
    fiterr=np.linalg.norm(fitted-centers,axis=1)
    approved=int(np.count_nonzero(fiterr<9/scale))
    if approved < len(points)*(.56 if number == 3 else .70):
        print(number,"fit",approved,len(points),flush=True)
        continue
    inv=np.linalg.inv(matrix)
    aligned=rectify(frame,inv)
    records=[]
    inferred=0
    for square, kind in EXPECTED.items():
        x,y=grid_point(square)
        ellipse=transform_points(matrix,np.column_stack((x+MANUAL_RADIUS*CIRCLE_X,y+MANUAL_RADIUS*CIRCLE_Y)))
        bounds=bounds_on_frame((*ellipse.min(axis=0),*ellipse.max(axis=0)),frame.shape)
        if bounds is None:
            continue
        disc=find_disc(aligned,(x,y),max_distance=.33,min_support=.34)
        if disc is not None:
            rim=transform_points(matrix,np.column_stack((disc.x+disc.radius*CIRCLE_X,disc.y+disc.radius*CIRCLE_Y)))
            selection=bounds_on_frame((*rim.min(axis=0),*rim.max(axis=0)),frame.shape)
            if selection is not None:
                bounds=selection
        elif square not in points:
            inferred+=1
        records.append(to_yolo(bounds,kind,frame.shape))
    lab=destination/"labels"/Path(row["image"]).with_suffix(".txt").name
    lab.write_text("".join(f"{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}\n" for c,x,y,w,h in records),encoding="utf8")
    row.update(status="manual_cropped",boxes=len(records),manual_anchors=approved,
               projected_count=inferred,matrix=inv.tolist())
    result.append(row)
    print(number,len(records),inferred,round(float(np.median(fiterr))*scale,2),flush=True)
(destination/"manual-audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
write_preview(result,source,destination)


