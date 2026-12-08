"""--profile sdtagnet on a real KITScenes copy: SDTagNet's OSM prior in the MapTRv2 infos. Skipped without the test
set or the SD snapshots (KITSCENES_SD_MAPS, default: the copy's openstreetmap_sd_maps/, read only)."""

import os
import pickle
import warnings

import numpy as np
import pytest

from conftest import ROOT_EXTRACTED
from kitscenes_map_converter import ExportConfig, export

SD_MAPS = os.environ.get("KITSCENES_SD_MAPS", os.path.join(ROOT_EXTRACTED or "", "openstreetmap_sd_maps"))
OSM_KEYS = ("osm_map_nodes_pts", "osm_map_nodes_tags", "osm_map_ways_pts", "osm_map_ways_tags",
            "osm_map_relations_tags", "osm_map_relations_node_member_indices", "osm_map_relations_way_member_indices",
            "osm_map_relations_relation_member_indices", "osm_map_relations_node_member_tags",
            "osm_map_relations_way_member_tags", "osm_map_relations_relation_member_tags")

pytestmark = pytest.mark.skipif(not (ROOT_EXTRACTED and os.path.isdir(os.path.join(SD_MAPS, "paper_2026-05-03"))),
                                reason="no KITScenes test set or no paper SD snapshots (KITSCENES_SD_MAPS)")


@pytest.fixture(scope="module", params=["scene", "paper_2026-05-03"], ids=["weekly", "paper"])
def exported(request, tmp_path_factory):
    out = tmp_path_factory.mktemp("sdtagnet")
    scene = sorted(os.listdir(os.path.join(ROOT_EXTRACTED, "data", "val")))[0]
    cfg = ExportConfig.profile("sdtagnet", splits=("val",), scenes=(scene,), workers=1, sd_maps=SD_MAPS,
                               sd_snapshot=request.param)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOT_EXTRACTED, str(out), cfg, log=lambda s: None)
    with open(os.path.join(out, "maptrv2", "ll2_custom_map_infos_val.pkl"), "rb") as fh:
        return cfg, manifest, pickle.load(fh)


def test_osm_keys_in_every_sample(exported):
    cfg, manifest, infos = exported
    assert not manifest["failed_scenes"] and infos["samples"]
    snapshots = manifest["stats"]["val"]["sd_prior"]["snapshots"]
    if cfg.sd_snapshot == "scene":  # the default: the scene's recording week, text not double-encoded
        assert len(snapshots) == 1 and snapshots[0].endswith(".osm.pbf") and "_20" in snapshots[0]
        assert not any("Ã" in t for smp in infos["samples"] for t in smp["annotation"]["osm_map_ways_tags"])
    else:  # the paper run's 2026-05-03 files, text as SDTagNet's converter read it
        assert snapshots == ["paper_2026-05-03"] and infos["metadata"]["sd_prior"]["repair_encoding"] is False
    assert infos["metadata"]["sd_prior"]["snapshot"] == cfg.sd_snapshot
    for s in infos["samples"]:
        a = s["annotation"]
        assert set(OSM_KEYS) <= set(a)
        assert a["osm_map_nodes_pts"].dtype == np.float64 and a["osm_map_nodes_pts"].shape[1:] == (3,)
        assert len(a["osm_map_ways_pts"]) == len(a["osm_map_ways_tags"])
        assert all(w.ndim == 2 and w.shape[1] == 3 and len(w) >= 2 for w in a["osm_map_ways_pts"])
        assert len(a["osm_map_relations_tags"]) == len(a["osm_map_relations_way_member_indices"])
    a = infos["samples"][0]["annotation"]
    assert a["osm_map_ways_pts"], "a val scene in a city lies inside the snapshot"
    # 2.1 m below the base origin, rotated into the base frame: about -2.1 m near the vehicle
    near = np.concatenate(a["osm_map_ways_pts"])
    near = near[np.linalg.norm(near[:, :2], axis=1) < 10]
    assert len(near) == 0 or abs(np.median(near[:, 2]) + 2.1) < 0.5
    # the labels are MapQR's layout with the map vertices (no resampling to 20 points)
    lines = [p for k in cfg.classes for p in a.get(k, []) if not k.startswith("te_")]
    assert lines and any(len(p) != 20 for p in lines)
