"""The resume cache and the failed-scene list, without data."""

import os

import numpy as np
import pytest

from kitscenes_map_converter import ExportConfig, RunOptions
from kitscenes_map_converter.cli import parse_args, run_options_from_args
from kitscenes_map_converter.resume import (FAILED_LIST, ResumeStore, file_digest, key_description, read_scene_list,
                                            scene_fingerprint, write_failed_list)

DATASET = {"split_definition": {"name": "x", "id": "0"}, "kitscenes_api": "0", "dataset_manifest": "m", "dataset_manifest_sha256": None}


def _rec(sid, split="train"):
    return {"scene_id": sid, "output_split": split, "frames": [{"T": np.eye(4), "gt": {"a": [np.ones((3, 3), "f4")]}}]}


def _summary(sid, split="train"):
    return {"scene_id": sid, "output_split": split, "n_frames": 1}


def test_key_ignores_the_selection_not_the_options(tmp_path):
    def key(**kw):
        return ResumeStore(str(tmp_path), key_description("/data", ExportConfig(**kw), DATASET)).key

    base = key()
    assert key(workers=16, splits=("val",), scenes=("a",), include_overlap=True, include_map_change=True) == base
    assert key(sampling="fixed30") != base and key(frame="base") != base and key(prefix="x") != base
    assert ResumeStore(str(tmp_path), key_description("/other", ExportConfig(), DATASET)).key != base
    desc = key_description("/data", ExportConfig(), DATASET)
    assert {"converter", "converter_source", "kitscenes", "kitscenes_source", "lanelet2", "numpy",
            "python"} <= set(desc["versions"])


def test_scenes_splits_and_clear(tmp_path):
    store = ResumeStore(str(tmp_path), key_description("/data", ExportConfig(), DATASET))
    store.open()
    assert os.path.isfile(os.path.join(store.dir, "key.json"))
    store.save_scene("train", "a", _rec("a"), _summary("a"))
    assert store.has_scene("train", "a") and not store.has_scene("val", "a")
    assert store.load_summary("train", "a") == _summary("a")  # without loading the record
    back = store.load_scene("train", "a")
    assert back["frames"][0]["gt"]["a"][0].flags.owndata  # protocol 4: not a view of a bytes object
    assert np.array_equal(back["frames"][0]["gt"]["a"][0], np.ones((3, 3), "f4"))
    assert back["frames"][0]["gt"]["a"][0].dtype == np.float32
    assert store.load_scene("val", "a") is None  # wrong split: not this entry
    with open(store._scene_path("train", "b"), "wb") as fh:  # a broken entry is computed again
        fh.write(b"\x80\x05truncated")
    assert store.load_scene("train", "b") is None and store.load_summary("train", "b") is None
    with open(store._scene_path("train", "c"), "wb") as fh:  # a record without its summary: computed again
        import pickle
        pickle.dump(_rec("c"), fh)
    assert store.load_summary("train", "c") is None and store.load_scene("train", "c") is None

    out_file = tmp_path / "infos.pkl"
    out_file.write_bytes(b"x")
    store.save_split("train", {"scenes": ["a", "b"], "failed": {}, "labels_provenance": "L1",
                               "outputs": {str(out_file): file_digest(str(out_file))}})
    assert store.finished_split("train", ["a", "b"], "L1")["scenes"] == ["a", "b"]
    assert store.finished_split("train", ["a"], "L1") is None  # other scenes
    assert store.finished_split("val", ["a", "b"], "L1") is None
    assert store.finished_split("train", ["a", "b"], "L2") is None  # another provenance (settings, data, code)
    out_file.write_bytes(b"y")  # same size, other content: written by another run since
    assert store.finished_split("train", ["a", "b"], "L1") is None
    out_file.write_bytes(b"x")
    assert store.finished_split("train", ["a", "b"], "L1") is not None
    out_file.unlink()
    assert store.finished_split("train", ["a", "b"], "L1") is None  # files gone: redone

    assert store.scene_ids("train") == ["a", "b", "c"] and store.scene_ids("val") == []
    store.drop_scenes("train", ["a", "b"])
    assert not store.has_scene("train", "a")
    out_file.write_bytes(b"x")
    store.save_city("Karlsruhe", {"scenes": ["a"]}, str(out_file))
    assert store.finished_city("Karlsruhe", {"scenes": ["a"]}) == str(out_file)
    assert store.finished_city("Karlsruhe", {"scenes": ["a", "b"]}) is None
    out_file.write_bytes(b"z")
    assert store.finished_city("Karlsruhe", {"scenes": ["a"]}) is None  # overwritten since
    out_file.unlink()
    assert store.finished_city("Karlsruhe", {"scenes": ["a"]}) is None  # file missing

    other = ResumeStore(str(tmp_path), key_description("/data", ExportConfig(frame="base"), DATASET))
    other.open()
    assert store.other_keys() == [other.key]
    store.open(fresh=True)  # fresh: this key's entries are gone, the other key's stay
    assert not os.path.exists(os.path.join(store.dir, "splits")) and os.path.isdir(other.dir)
    assert store.finished_city("Karlsruhe", {"scenes": ["a"]}) is None


def test_failed_list(tmp_path):
    out = str(tmp_path)
    assert write_failed_list(out, {}) is None and not (tmp_path / FAILED_LIST).exists()
    path = write_failed_list(out, {"b": "val: WorkerCrash: killed by SIGSEGV\nsecond line", "a": "train: x"})
    assert read_scene_list(path) == {"a": "train: x", "b": "val: WorkerCrash: killed by SIGSEGV second line"}
    assert write_failed_list(out, {}) is None and not os.path.exists(path)
    # AFMN's lists: one id per line, '#' comments
    afmn = tmp_path / "known_crash_scenes.txt"
    afmn.write_text("# scenes that segfault\n\nscene-1\n  scene-2   # map bug\n")
    assert read_scene_list(str(afmn)) == {"scene-1": "", "scene-2": "map bug"}


def test_run_options(tmp_path):
    with pytest.raises(ValueError):
        RunOptions(retries=-1)
    with pytest.raises(ValueError):
        RunOptions(scene_timeout=0)
    with pytest.raises(ValueError):
        RunOptions(keep_cache=True, drop_cache=True)
    lst = tmp_path / "skip.txt"
    lst.write_text("x  # crashes\ny\n")
    a = parse_args(["root", "out", "--profile", "afmn", "--skip-scenes", str(lst), "z", "--skip-failed",
                    "--retries", "1", "--scene-timeout", "600", "--max-crashes", "0", "--fresh", "--keep-cache"])
    run = run_options_from_args(a)
    assert run == RunOptions(resume=True, fresh=True, keep_cache=True, retries=1, scene_timeout=600.0, max_crashes=0,
                             skip_scenes=("x", "y", "z"), skip_failed=True)
    assert run_options_from_args(parse_args(["root", "out"])) == RunOptions()
    assert run_options_from_args(parse_args(["root", "out", "--no-resume"])).resume is False
    assert run_options_from_args(parse_args(["root", "out", "--drop-cache"])).drop_cache is True


def test_max_frames_option():
    from kitscenes_map_converter.cli import config_from_args

    cfg = config_from_args(parse_args(["root", "out", "--max-frames", "20"]))
    assert cfg.max_frames == 20 and cfg.to_dict()["max_frames"] == 20
    assert "max_frames" not in ExportConfig().to_dict()  # unset: manifests as before
    with pytest.raises(ValueError):
        ExportConfig(max_frames=0)
    a = ResumeStore("/x", key_description("/data", ExportConfig(), DATASET)).key
    assert ResumeStore("/x", key_description("/data", ExportConfig(max_frames=20), DATASET)).key != a


def test_label_set_conflicts(tmp_path):
    import json

    from kitscenes_map_converter.writers import afmn

    cfg = ExportConfig.profile("afmn")
    out = str(tmp_path)
    assert afmn.label_set_conflicts(out, cfg) == []  # no label set yet
    label_dir = tmp_path / "afmn" / "labels" / afmn.label_set_name(cfg)
    label_dir.mkdir(parents=True)
    old = {"scenes": {"s1": 3}, "n_points_lanes": 60, "n_points_te": 20, "max_height_diff": None, "coord_dim": 3,
           "geometry_version": "3d_v1", "z_range": [-5.0, 10.0], "taxonomy_version": "v3",
           "converter_settings": afmn.label_settings(cfg)}
    (label_dir / "manifest.json").write_text(json.dumps(old))
    (label_dir / "s1.pkl").write_bytes(b"x")
    assert afmn.label_set_conflicts(out, cfg) == []
    # a label set of taxonomy v2 has no te_ts_crossbuck
    (label_dir / "manifest.json").write_text(json.dumps({**old, "taxonomy_version": "v2"}))
    assert afmn.label_set_conflicts(out, cfg) == ["taxonomy_version: 'v2' there, 'v3' in this run"]
    simple = ExportConfig.profile("afmn", grouping="maptr_simple")
    simple_dir = tmp_path / "afmn" / "labels" / afmn.label_set_name(simple)
    simple_dir.mkdir()
    (simple_dir / "manifest.json").write_text(json.dumps({**old, "taxonomy_version": "v2",
                                                          "converter_settings": afmn.label_settings(simple)}))
    assert afmn.label_set_conflicts(out, simple) == []  # its 3 classes did not change
    (label_dir / "manifest.json").write_text(json.dumps(old))
    bad = afmn.label_set_conflicts(out, ExportConfig.profile("afmn", sampling="fixed30"))
    assert bad[0] == "n_points_lanes: 60 there, 30 in this run" and "converter_settings.sampling" in bad[-1]
    assert afmn.label_set_conflicts(out, ExportConfig.profile("afmn", z_range=(-3.0, 10.0)))
    without = {k: v for k, v in old.items() if k != "converter_settings"}  # not written by this converter
    (label_dir / "manifest.json").write_text(json.dumps(without))
    assert any(b.startswith("converter_settings.frame") for b in afmn.label_set_conflicts(out, cfg))
    (label_dir / "manifest.json").write_text(json.dumps(old))
    bad = afmn.label_set_conflicts(out, ExportConfig.profile("afmn", frame="road", roi=(-40.0, -25.0, 60.0, 25.0)))
    assert any(b.startswith("converter_settings.frame") for b in bad)
    assert any(b.startswith("converter_settings.roi") for b in bad)  # same 100 x 50 name, other box
    assert afmn.reset_label_set(out, cfg) == ["s1"]
    assert not list(label_dir.iterdir()) and afmn.label_set_conflicts(out, cfg) == []


def test_scene_cache_follows_the_data_fingerprint(tmp_path):
    root = tmp_path / "root"
    folder = root / "data" / "train" / "s1"
    (folder / "calibration").mkdir(parents=True)
    (folder / "poses.txt").write_text("0 0 0\n")
    (folder / "calibration" / "calib.json").write_text("{}")
    fp = scene_fingerprint(str(root), "train", "s1")
    assert fp["poses.txt"][0] == 6 and fp["maps/map.osm"] is None and fp["calibration/calib.json"] is not None
    store = ResumeStore(str(tmp_path / "out"), key_description("/data", ExportConfig(), DATASET))
    store.open()
    store.save_scene("train", "s1", _rec("s1"), {**_summary("s1"), "fingerprint": fp})
    assert store.load_summary("train", "s1", fp) is not None and store.load_scene("train", "s1", fp) is not None
    (folder / "calibration" / "calib.json").write_text('{"changed": 1}')  # an in-place fix of the data
    fp2 = scene_fingerprint(str(root), "train", "s1")
    assert fp2 != fp
    assert store.load_summary("train", "s1", fp2) is None and store.load_scene("train", "s1", fp2) is None
