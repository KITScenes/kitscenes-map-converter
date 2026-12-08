"""kitscenes_map_converter.sdtagnet on the release (read only). Skipped unless KITSCENES_TESTSET is a release copy
with the SD maps of Sindelfingen and its scenes."""

import os
from pathlib import Path

import pytest

import kitscenes
from kitscenes.map import Region
from kitscenes.sdmap._files import PAPER_SNAPSHOT, sd_map_files

from conftest import ROOT_EXTRACTED
from kitscenes_map_converter.sdtagnet import to_sdtagnet

_HAS_MAPS = bool(ROOT_EXTRACTED) and PAPER_SNAPSHOT in sd_map_files(
    Path(ROOT_EXTRACTED) / "openstreetmap_sd_maps").get("Sindelfingen", {})
pytestmark = pytest.mark.skipif(not _HAS_MAPS, reason="KITSCENES_TESTSET is not a release copy with openstreetmap_sd_maps/")

#: Sindelfingen train scenes that lie (partly) outside the 2026-05-03 snapshot's download box, and how many of their
#: frames have no SD data at all in SDTagNet's 60 x 30 m patch: the 239 empty frames of the SDTagNet labels. The
#: weekly snapshots cover them (3 km around every scene).
OUTSIDE = {"a18b7d47": 100, "dbdaea96": 130, "b3d0df28": 9}


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    if not os.environ.get("KITSCENES_CACHE"):
        mp.setenv("KITSCENES_CACHE", str(tmp_path_factory.mktemp("kitscenes_cache")))
    found = kitscenes.open(ROOT_EXTRACTED, splits=["train"]).filter(city="Sindelfingen")
    if not all(any(s.startswith(p) for s in found.scene_ids) for p in OUTSIDE):
        mp.undo()
        pytest.skip("KITSCENES_TESTSET does not hold the release's Sindelfingen scenes")
    yield found
    mp.undo()


def test_frames_outside_the_paper_snapshot_are_empty(ds):
    smap = ds.sd_map("Sindelfingen", snapshot=PAPER_SNAPSHOT)
    for prefix, empty_frames in OUTSIDE.items():
        scene = ds[next(s for s in ds.scene_ids if s.startswith(prefix))]
        empty = 0
        for i in range(scene.num_frames):
            pose = scene.frame(i).pose
            if smap.covers(pose.xyz[None, :2], 100.0)[0]:
                continue
            d = to_sdtagnet(smap, pose, Region(30, 30, 15, 15))
            empty += len(d["osm_map_nodes_pts"]) == 0 and not d["osm_map_ways_pts"]
        assert empty == empty_frames


def test_weekly_snapshot_has_no_empty_frame(ds):
    for prefix in OUTSIDE:
        scene = ds[next(s for s in ds.scene_ids if s.startswith(prefix))]
        empty = sum(not to_sdtagnet(scene.sd_map, scene.frame(i).pose, Region(30, 30, 15, 15))["osm_map_ways_pts"]
                    for i in range(0, scene.num_frames, 10))
        assert empty == 0
