"""The options of SDTagNet's KITScenes converter and AFMN's layout on a real KITScenes copy (one val scene).

Skipped without a copy (KITSCENES_TESTSET). The comparison with the ports' own converters is in the README.
"""

import json
import os
import pickle
import warnings

import numpy as np
import pytest

from conftest import ROOT_EXTRACTED
from kitscenes_map_converter import ExportConfig, export

pytestmark = pytest.mark.skipif(not ROOT_EXTRACTED, reason="no KITScenes test set (KITSCENES_TESTSET)")


def _scene():
    return sorted(os.listdir(os.path.join(ROOT_EXTRACTED, "data", "val")))[0]


def _run(tmp_path, **kw):
    cfg = ExportConfig.profile(kw.pop("profile", "mapqr"), splits=("val",), scenes=(_scene(),), workers=1, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOT_EXTRACTED, str(tmp_path), cfg, log=lambda s: None)
    assert not manifest["failed_scenes"]
    return cfg, manifest


def _infos(out, cfg):
    with open(os.path.join(out, "maptrv2", f"{cfg.prefix}_map_infos_val.pkl"), "rb") as fh:
        return pickle.load(fh)


def test_masked_elements(tmp_path):
    cfg, _ = _run(tmp_path / "all", masked_elements=("all",), virtual=True)
    full = _infos(tmp_path / "all", cfg)["samples"]
    for s in full:
        a = s["annotation"]
        assert s["masked_elements"] == ["all"]
        for key in cfg.classes:
            assert a[key + "_masked"].dtype == bool and a[key + "_masked"].all() and len(a[key + "_masked"]) == len(a[key])
            assert a[key + "_masked_indices"].tolist() == list(range(len(a[key])))
    cfg, _ = _run(tmp_path / "lane", masked_elements=("ego_lane",))
    lane = _infos(tmp_path / "lane", cfg)["samples"]
    masked = sum(int(s["annotation"][k + "_masked"].sum()) for s in lane for k in cfg.classes)
    assert 0 < masked < sum(len(s["annotation"][k]) for s in lane for k in cfg.classes)
    assert not any(s["annotation"][k + "_masked"].any() for s in lane for k in cfg.classes if k.startswith("te_"))
    cfg, _ = _run(tmp_path / "types", masked_elements=("Solid", "te_ts_stop"))
    for s in _infos(tmp_path / "types", cfg)["samples"]:
        a = s["annotation"]
        assert a["solid_masked"].all() and a["te_ts_stop_masked"].all() and not a["dashed_masked"].any()
    cfg, _ = _run(tmp_path / "whole", masked_elements=("random_whole_dataset",))
    whole = _infos(tmp_path / "whole", cfg)["samples"]
    assert len(whole) == 7 * len(lane) and whole[0]["masked_elements"] == ["ego_lane"]
    assert whole[0]["token"] == whole[6]["token"] != whole[7]["token"]


def test_ignore_map_elevation_maptr_simple_virtual(tmp_path):
    cfg, _ = _run(tmp_path, grouping="maptr_simple", virtual=True, ignore_map_elevation=True, sampling="vertices")
    assert set(cfg.classes) >= {"road_border", "divider", "virtual", "pedestrian_crossing", "te_stop_line"}
    infos = _infos(tmp_path, cfg)
    assert infos["metadata"]["ignore_map_elevation"] and infos["metadata"]["grouping"] == "maptr_simple"
    s = infos["samples"][0]
    assert s["e2g_translation"][2] == pytest.approx(2.1)
    near = np.concatenate([p for p in s["annotation"]["road_border"] + s["annotation"]["divider"]])
    near = near[np.linalg.norm(near[:, :2], axis=1) < 10]
    assert abs(np.median(near[:, 2]) + 2.1) < 0.3  # the flat map 2.1 m below the base frame
    assert any(len(s["annotation"]["virtual"]) for s in infos["samples"])


def test_afmn_layout(tmp_path):
    cfg, _ = _run(tmp_path, profile="afmn", infos_suffix="_3d")
    _run(tmp_path, profile="afmn", infos_suffix="_3d", grouping="maptr_simple")
    with open(tmp_path / "afmn" / "kitscenes_map_infos_val_3d.pkl", "rb") as fh:
        infos = pickle.load(fh)
    scene = _scene()
    assert set(infos["id2map"][scene]) == {"default_100x50_3d_v1", "maptr_simple_100x50_3d_v1"}
    s = infos["samples"][0]
    assert s["prev"] == -1 and s["frame_idx"] == 0 and set(s["cams"]) == set(cfg.cameras)
    with open(tmp_path / "afmn" / infos["id2map"][scene]["default_100x50_3d_v1"], "rb") as fh:
        payload = pickle.load(fh)
    assert (payload["coord_dim"], payload["coordinate_frame"], payload["geometry_version"], payload["z_range"]) == \
        (3, "ego", "3d_v1", [-5.0, 10.0])
    assert (payload["n_points_lanes"], payload["n_points_te"], payload["extent"]) == (60, 20, [100.0, 50.0])
    frame = payload["frames"][0]
    assert not {"virtual", "unknown", "te_ts_misc"} & set(frame)
    assert all(len(p) == (20 if k.startswith("te_") else 60) for k, v in frame.items() if not k.startswith("_") for p in v)
    for a, i, b, j in frame["_te_edges"]:
        assert i in frame["_instance_ids"][a] and j in frame["_instance_ids"][b]
    with open(tmp_path / "afmn" / infos["id2map"][scene]["maptr_simple_100x50_3d_v1"], "rb") as fh:
        simple = pickle.load(fh)["frames"][0]
    assert set(simple) - {"_instance_ids", "_te_edges", "_sentinel_dropped"} <= {"divider", "boundary", "ped_crossing"}
    manifest = json.loads((tmp_path / "afmn" / "labels" / "default_100x50_3d_v1" / "manifest.json").read_text())
    assert manifest["grouping"] == "default" and scene in manifest["scenes"] and "observed_z_range" in manifest
