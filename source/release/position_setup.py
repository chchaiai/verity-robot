"""Validate a photographed Xiangqi position and review uncertain glyphs."""
from collections import Counter
import base64
import json
import os
import re
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from robot import chess, manual_chess as manual
from robot.colour_read import name

TOKENHUB = "https://tokenhub.tencentmaas.com/v1/chat/completions"
KEY_NAME = "TENCENT_TOKENHUB_API_KEY"
MODEL = "hy4-flash"
CAPACITY = dict(zip("rnbakcp",(2,2,2,2,1,2,5)))


def initial_position(cells, black=False):
    for side in (str.isupper,str.islower):
        seen = Counter(piece.lower() for piece in cells.values() if side(piece))
        if seen["k"] != 1 or any(q>CAPACITY.get(kind,0) for kind,q in seen.items()):
            raise ValueError("请核对双方将帅和棋子数量。")
    red = next(point for point,piece in cells.items() if piece=="K")
    dark = next(point for point,piece in cells.items() if piece=="k")
    for square, piece in cells.items():
        x,y = square
        local_y = y if piece.isupper() else 9-y
        kind = piece.lower()
        if kind in ("k","a") and (x not in (3,4,5) or local_y>2):
            raise ValueError(f"{name(y*9+x)} 的将帅或士仕超出九宫。")
        if kind == "b" and local_y>4:
            raise ValueError(f"{name(y*9+x)} 的象相不能过河。")
        if kind == "p" and local_y<3:
            raise ValueError(f"{name(y*9+x)} 的兵卒位置需核对。")
    if red[0]==dark[0] and not any((red[0],y) in cells for y in range(red[1]+1,dark[1])):
        raise ValueError("将帅相对，请核对中间的棋子。")

    board = list(chess.initial)
    for y in range(10):
        for x in range(9):
            board[chess.parse(manual.square_name((x,y)))] = cells.get((x,y),".")
    position=chess.Position("".join(board),0)
    turn=position.rotate() if black else position
    opposing=turn.board.find("k")
    if any(to==opposing for _,to in turn.gen_moves()):
        raise ValueError("非行棋方处于被将状态，请核对棋局或轮到谁走。")
    ranks = []
    for y in reversed(range(10)):
        rank = "".join(cells.get((x,y),".") for x in reversed(range(9)))
        ranks.append(re.sub(r"\.+",lambda m:str(len(m[0])),rank))
    return position, "/".join(ranks) + (" b" if black else " w") + " - - 0 1"


def configured():
    return bool(os.environ.get(KEY_NAME, "").strip())


def review_chips(patches, uncertain):
    key=os.environ.get(KEY_NAME,"").strip()
    if not key:
        raise ValueError("腾讯云 Key 尚未配置。")
    columns=min(4,len(uncertain))
    rows=(len(uncertain)+columns-1)//columns
    sheet=np.full((rows*136,columns*136,3),244,np.uint8)
    allowed={}
    for k,(index,side) in enumerate(uncertain.items()):
        x,y=(k%columns)*136,(k//columns)*136
        sheet[y+23:y+127,x+16:x+120]=cv2.resize(patches[index],(104,104),interpolation=cv2.INTER_CUBIC)
        cell=name(index)
        cv2.putText(sheet,cell,(x+16,y+18),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1,cv2.LINE_AA)
        allowed[cell]=side
    ok, encoded=cv2.imencode(".jpg",sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
    if not ok:
        raise ValueError("无法生成棋子复核图。")
    image="data:image/jpeg;base64,"+base64.b64encode(encoded).decode("ascii")
    legend="、".join(f"{cell}（{'红' if side==1 else '黑'}）" for cell,side in allowed.items())
    prompt=("识别图片中每张中国象棋棋子小图的棋种。只输出一个 JSON 对象，键为格名，值为 N 马、R 车、"
            "B 象相、A 士仕、K 将帅、C 炮、P 兵卒中的一个大写字母。无法确认用 ?。"
            f"已知颜色与要求的格名为：{legend}。务必只判断各小图中间的棋子，不推测走法。")
    body=json.dumps({"model":MODEL,"messages":[{"role":"user","content":[
        {"type":"text","text":prompt},{"type":"image_url","image_url":{"url":image,"detail":"high"}}
    ]}],"stream":False,"temperature":0,"max_tokens":1024,"reasoning_effort":"low"}).encode("utf8")
    request=Request(TOKENHUB,body,{"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    try:
        with urlopen(request,timeout=18) as response:
            answer=json.loads(response.read(256*1024))
        text=answer["choices"][0]["message"]["content"].strip()
        text=re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$","",text,flags=re.I)
        result=json.loads(text)
        if not isinstance(result,dict) or not set(result) <= set(allowed):
            raise ValueError("格名不吻合")
    except (URLError,OSError,ValueError,KeyError,IndexError,TypeError,AttributeError) as error:
        raise ValueError("腾讯云复核未返回可用结果，请重新取景或检查连接。") from error
    return {
        index:(result[name(index)] if side==1 else result[name(index)].lower())
        for index,side in uncertain.items()
        if isinstance(result.get(name(index)),str) and len(result[name(index)])==1
        and result[name(index)] in "RNBAKCP"
    }
