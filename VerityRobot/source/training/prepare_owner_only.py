"""Build the three lists exclusively from the registered local camera and phone originals."""
from collections import Counter
from pathlib import Path
import shutil
import yaml
from experiment_data import load, save
from train_chess import ROOT, CLASS_NAMES
from tune_chess import sha256, read_labels

DATA = ROOT / "dataset-owner-only-20261126"
ORIGINALS = Path("G:/chess_trainset")
REVIEW = ROOT / "dataset-lrcp-20261126-5ca86171"
REGISTRY = ROOT / "settings/owner-only-data.json"
ROLES = {
    "frame_20261126_015300_241a519d": ("train", "camera-0153"),
    "frame_20261125_235841_95fa3d1f": ("val", "camera-midnight"),
    "frame_20261126_000130_52443308": ("val", "camera-midnight"),
    "mobile_photos": ("test", "mobile_photos"),
}

def build():
    policy_path = ROOT / "settings/owner-photo-test.json"
    policy = load(policy_path)
    photos = {p["sha256"]: p for p in policy["photos"]}
    registered, groups = {}, {}
    for old_part, entries in load(REVIEW / "sample-manifest.json")["splits"].items():
        for sample in entries:
            name, stream = sample["name"], sample["stream"]
            role, group = ROLES[stream]
            original = ORIGINALS / name
            label = REVIEW / "labels" / old_part / (original.stem + ".txt")
            img_sha, lab_sha = sha256(original), sha256(label)
            if (img_sha, lab_sha) != (sample["frame_sha256"], sample["label_sha256"]):
                raise ValueError(f"原图或复核标注变化 {name}")
            if role == "test":
                record = photos[img_sha]
                raw_label = Path(record["canonical"]).with_suffix(".txt")
                lab_sha = record["label_sha256"]
                label = raw_label if sha256(raw_label) == lab_sha else Path(record["canonical_label"])
                if sha256(label) != lab_sha:
                    raise ValueError(f"本人照片标注与预登记不符 {name}")
                record["canonical_label"] = str(raw_label if label == raw_label else DATA / "labels" / role / (original.stem + ".txt"))
            elif not name.startswith(stream + "_"):
                raise ValueError(f"录像帧来源无效 {name}")
            if img_sha in registered:
                raise ValueError(f"重复收录 {name}")
            rel = Path("images") / role / name
            for src, dst, expected in ((original,DATA / rel,img_sha),(label,DATA / "labels" / role / (original.stem + ".txt"),lab_sha)):
                dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists(): shutil.copyfile(src,dst)
                if sha256(dst) != expected: raise ValueError(str(dst))
            meta=dict(group=group,source=sample["source"],stream=stream,original=str(original),synthetic=False)
            groups[rel.as_posix()]=meta
            registered[img_sha]=dict(role=role,group=group,source=meta["source"],stream=stream,original=str(original),label_sha256=lab_sha,reviewed_label=str(DATA / "labels" / role / (original.stem + ".txt")) if role == "test" else str(label))
    assert {h for h,r in registered.items() if r["role"]=="test"}==set(photos)
    save(policy_path,policy)
    save(REGISTRY,dict(scope="owner_only",original_directory=str(ORIGINALS),images=registered))
    save(DATA / "groups.json",groups)
    config=dict(path=str(DATA), train="images/train",val="images/val",test="images/test",names=list(CLASS_NAMES),groups="groups.json",preserve_validation=True,evaluation_scope="owner_only")
    (DATA / "data.yaml").write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding="utf8")
    print(dict(Counter(r["role"] for r in registered.values())))
if __name__=="__main__": build()

