"""Split definitions: the plan, the options and the metadata. Real-data tests skip without a test set."""

import json
import pickle
import warnings

import pytest

from conftest import ROOT_EXTRACTED
from kitscenes_map_converter import ExportConfig, export
from kitscenes_map_converter.cli import main
from kitscenes_map_converter.resume import key_description
from kitscenes_map_converter.scenes import plan_scenes

needs_data = pytest.mark.skipif(not ROOT_EXTRACTED, reason="no KITScenes test set (KITSCENES_TESTSET)")
DEFAULT = {"name": "v2.0.0_default_geosplit", "id": "d863fd7751539f2f"}


def _mine(ds, path):
    """The default with the val scenes on disk in train and a holdout of one train and the overlap scenes on disk."""
    from kitscenes.splits import SplitDefinition, default_split

    mapping = dict(default_split().assignments)
    on_disk = {sid: ds.split_of(sid) for sid in ds.scene_ids}
    for sid, folder in on_disk.items():
        if folder == "val":
            mapping[sid] = "train"
        elif folder == "overlap_train_val":
            mapping[sid] = "holdout"
    mapping[min(sid for sid, folder in on_disk.items() if folder == "train")] = "holdout"
    SplitDefinition("mine", mapping).to_csv(path)
    return on_disk


def test_include_options_are_for_the_default(tmp_path, capsys):
    for name in (None, "default", "v2.0.0_default_geosplit"):
        assert ExportConfig(split_definition=name, include_overlap=True, include_map_change=True).default_split_definition
    with pytest.raises(ValueError, match="include_map_change and include_overlap are for the default"):
        ExportConfig(split_definition="mine.csv", include_overlap=True)
    assert main([str(tmp_path), str(tmp_path / "out"), "--split-definition", "mine.csv", "--include-map-change"]) == 2
    assert "are for the default split definition" in capsys.readouterr().err
    assert ExportConfig(split_definition="mine.csv").to_dict()["split_definition"] == "mine.csv"


@needs_data
def test_default_plan_is_the_folders(tmp_path):
    import kitscenes
    from kitscenes.splits import default_split

    ds = kitscenes.open(ROOT_EXTRACTED)
    folders = plan_scenes(ds, ExportConfig(splits=("train", "val", "test")))
    assert folders.split_definition == DEFAULT and folders.label_free == ("test",)
    assert all(ds.split_of(sid) == split == folder for split, scenes in folders.splits.items() for sid, folder in scenes)
    default_split().to_csv(tmp_path / "copy.csv")  # the same content under another name: the definition's plan
    copy = plan_scenes(ds, ExportConfig(splits=("train", "val", "test"), split_definition=str(tmp_path / "copy.csv")))
    assert copy.splits == folders.splits and copy.label_free == folders.label_free
    assert copy.split_definition == {"name": "v2.0.0_default_geosplit", "id": DEFAULT["id"]}


@needs_data
def test_plan_with_a_definition(tmp_path):
    import kitscenes

    ds = kitscenes.open(ROOT_EXTRACTED)
    on_disk = _mine(ds, tmp_path / "mine.csv")
    cfg = ExportConfig(splits=("train", "holdout", "test"), split_definition=str(tmp_path / "mine.csv"))
    plan = plan_scenes(ds, cfg)
    assert list(plan.splits) == ["train", "holdout", "test"] and plan.label_free == ("test",)
    assert plan.split_definition["name"] == "mine" and plan.split_definition["id"] != DEFAULT["id"]
    assert {folder for _, folder in plan.splits["train"]} == {"train", "val"}
    assert {folder for _, folder in plan.splits["holdout"]} == {"train", "overlap_train_val"}
    assert all(on_disk[sid] == folder for scenes in plan.splits.values() for sid, folder in scenes)
    assert any("holdout:" in n and "from train, overlap_train_val" in n for n in plan.notes)
    with pytest.raises(ValueError, match="no scenes on disk"):
        plan_scenes(ds, ExportConfig(splits=("val",), split_definition=cfg.split_definition))
    with pytest.raises(ValueError, match="not in the split definition mine"):
        plan_scenes(ds, ExportConfig(splits=("nope",), split_definition=cfg.split_definition))
    with pytest.raises(ValueError, match="test-e2e scenes"):
        plan_scenes(ds, ExportConfig(splits=("test-e2e",), split_definition=cfg.split_definition))
    holdout = plan.splits["holdout"][0][0]
    with pytest.raises(ValueError, match=f"{holdout} is a scene of holdout"):
        plan_scenes(ds, ExportConfig(splits=("train",), scenes=(holdout,), split_definition=cfg.split_definition))


@needs_data
def test_export_records_the_definition(tmp_path):
    import kitscenes

    from kitscenes.map import _lanelet2

    ds = kitscenes.open(ROOT_EXTRACTED)
    on_disk = _mine(ds, tmp_path / "mine.csv")
    cfg = ExportConfig(splits=("holdout",), split_definition=str(tmp_path / "mine.csv"), workers=0, max_frames=8,
                       city_gt=False, chaining="scene" if _lanelet2.has_reusable_map_data() else "frame")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOT_EXTRACTED, str(tmp_path / "out"), cfg, log=lambda s: None)
    want = manifest["dataset"]["split_definition"]
    assert want["name"] == "mine" and want["id"] != DEFAULT["id"] and not manifest["failed_scenes"]
    files = manifest["files"]["holdout"]
    assert files["maptrv2"].endswith("kitscenes_map_infos_holdout.pkl")
    for key in ("maptrv2", "stream"):
        with open(files[key], "rb") as fh:
            doc = pickle.load(fh)
        assert doc["metadata"]["split_definition"] == want and doc["metadata"]["split"] == "holdout"
        assert {s["split"] for s in doc["samples"]} == {"train", "overlap_train_val"}  # the release folders
        assert all(on_disk[s["scene_id"]] == s["split"] for s in doc["samples"])
    with open(files["eval"], encoding="utf-8") as fh:
        assert json.load(fh)["meta"]["split_definition"] == want
    other = dict(manifest["dataset"], split_definition=DEFAULT)
    assert key_description(ROOT_EXTRACTED, cfg, manifest["dataset"]) != key_description(ROOT_EXTRACTED, cfg, other)
