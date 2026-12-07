"""Preserve the exact source, package versions, initial-weight hashes and dataset configuration."""
from importlib.metadata import distributions
from pathlib import Path
import shutil
import yaml
from experiment_data import load, save
from train_chess import ROOT
from tune_chess import sha256

def archive(folder, dataset):
    record=folder/"reproducibility.json"
    protocol=folder/"protocol.json"
    if record.exists() or not protocol.exists():return
    source=folder/"source"
    source.mkdir(exist_ok=True)
    names=["experiment.py","experiment_data.py","experiment_fit.py","experiment_metrics.py","experiment_report.py",
           "experiment_repro.py","train_chess.py","tune_chess.py","prepare_public_chess.py","prepare_physical_chess.py","prepare_owner_photo_experiment.py"]
    owner=load(protocol)["plan"].get("initialization")=="scratch"
    if owner: names=names[:8]+["prepare_owner_only.py"]
    shuffled=yaml.safe_load(dataset.read_text(encoding="utf-8-sig")).get("evaluation_scope")=="owner_reshuffled"
    if shuffled: names=names[:8]+["owner_reshuffle.py","owner_rotation.py","owner_operating.py"]
    for name in names:shutil.copyfile(ROOT/name,source/name)
    config=yaml.safe_load(dataset.read_text(encoding="utf-8-sig"))
    base=(dataset.parent/config.get("path",".")).resolve()
    inputs=folder/"input-metadata";inputs.mkdir(exist_ok=True)
    shutil.copyfile(dataset,inputs/"data.yaml")
    if config.get("groups"):shutil.copyfile(base/config["groups"],inputs/"groups.json")
    if (base/"sources.json").is_file():shutil.copyfile(base/"sources.json",inputs/"sources.json")
    if shuffled: shutil.copyfile(ROOT/"settings/owner-shuffled-20261126.json",inputs/"owner-shuffled-20261126.json")
    elif owner: shutil.copyfile(ROOT/"settings/owner-only-data.json",inputs/"owner-only-data.json")
    if (owner and not shuffled) or config.get("evaluation_scope")=="owner_photos_with_prior_exposure":
        shutil.copyfile(ROOT/"settings/owner-photo-test.json",inputs/"owner-photo-test.json")
    models=load(protocol)["plan"]["grid"]["model"]
    weights=[ROOT/"assets"/(m+".pt") for m in models]
    if owner:
        weights=[]
        import ultralytics
        shutil.copyfile(Path(ultralytics.__file__).parent/"cfg/models/26/yolo26.yaml",inputs/"yolo26.yaml")
    def files(paths):
        return {f.name:dict(bytes=f.stat().st_size,sha256=sha256(f)) for f in paths}
    packages={d.metadata["Name"]:d.version for d in distributions() if d.metadata["Name"]}
    save(record,dict(source_code=files(source/name for name in names),input_metadata=files(inputs.iterdir()),
                     initial_weights=files(weights),packages=packages,protocol_sha256=sha256(protocol)))

