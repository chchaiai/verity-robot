"""Download the seven requested public YOLO exports using the current Windows user's key."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile, BadZipFile
import hashlib
import json
import os
import sys
import time
import winreg
import requests
import yaml

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"roboflow-imports"
PROJECTS={"312s-workspace/xiangqi-super-dataset":1,"bananas-workspace-lcecp/scan-xiangqi":1,
          "312s-workspace/xiangqi-scara-yolo26":6,"ada-1dgaw/xiangqi-c8ogg-osqfl":1,
          "hhb-kgv8h/xiangqi-s7nwg":5,"chess-cpa8i/xiangqi-m3xvx":6,"lam-hoang-phuc/chinese-chess-qvq2u":1}

def user_key():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,"Environment") as env:
            return winreg.QueryValueEx(env,"ROBOFLOW_API_KEY")[0]
    except FileNotFoundError:return os.getenv("ROBOFLOW_API_KEY","")

def inspect(path):
    with ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError("ZIP 校验失败")
        names=z.namelist()
        config=next((n for n in names if n.rsplit("/",1)[-1]=="data.yaml"),None)
        if not config:raise ValueError("缺少 data.yaml")
        classes=yaml.safe_load(z.read(config))["names"]
        return dict(sha256=hashlib.file_digest(path.open("rb"),"sha256").hexdigest(),names=classes,
                    images=sum(n.lower().endswith((".jpg",".jpeg",".png",".webp")) for n in names))

def fetch(project,version,key,temp):
    name=project.replace("/","__")+f"-v{version}-yolov8.zip"
    destination=OUT/name
    if destination.exists():return inspect(destination)
    api=f"https://api.roboflow.com/{project}/{version}/yolov8"
    deadline=time.monotonic()+900
    while True:
        res=requests.get(api,params={"api_key":key},timeout=(15,60),allow_redirects=False)
        if res.status_code!=200:raise ValueError(f"导出请求 HTTP {res.status_code}")
        info=res.json()
        if info.get("ready") is not False:break
        if time.monotonic()>deadline:raise ValueError("服务端仍在生成，稍后可重试")
        time.sleep(4)
    link=(info.get("export") or {}).get("link","")
    if urlsplit(link).scheme!="https":raise ValueError("服务尚未提供 HTTPS 下载链接")
    partial=temp/name
    with requests.get(link,stream=True,timeout=(20,120)) as download:
        if download.status_code!=200:raise ValueError(f"下载 HTTP {download.status_code}")
        with partial.open("xb") as f:
            for chunk in download.iter_content(1<<20):f.write(chunk)
    meta=inspect(partial)
    try:partial.rename(destination)
    except FileExistsError:return inspect(destination)
    return meta

def main():
    key=user_key()
    if not key:
        print("请先通过项目中的“配置 Roboflow.cmd”完成本机授权。");return 2
    OUT.mkdir(exist_ok=True)
    tmpbase=Path("G:/CodexTemp/Verity Robot");tmpbase.mkdir(exist_ok=True,parents=True)
    results=[]
    with TemporaryDirectory(prefix="roboflow-",dir=tmpbase) as temp:
        for project,version in PROJECTS.items():
            record=dict(project=project,version=version)
            try:record.update(fetch(project,version,key,Path(temp)),status="downloaded")
            except (requests.RequestException,OSError,BadZipFile,KeyError,ValueError) as error:
                # Request exception strings can contain a signed URL or API key.
                record.update(status="failed",reason=str(error) if type(error) is ValueError and
                              str(error).startswith(("下载 HTTP ","导出请求 HTTP ","服务端仍在生成","ZIP 校验","缺少 data","服务尚未")) else type(error).__name__)
            results.append(record);print(project,record["status"],flush=True)
    (OUT/"download-results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
    return int(any(r["status"]=="failed" for r in results))
if __name__=="__main__":sys.exit(main())
