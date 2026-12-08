"""kitscenes_map_converter.sdtagnet on a small synthetic OpenStreetMap file (tests/sdmap_fixture.py)."""

import math

import numpy as np
import pytest

from kitscenes.map import Region
from kitscenes.schema import EgoPose
from kitscenes.sdmap import SDMap

from kitscenes_map_converter.sdtagnet import OSM_ANNOTATION_KEYS, tags_to_text, to_sdtagnet
from sdmap_fixture import ORIGIN, write_osm

EAST, NORTH = 0.0, math.pi / 2


def _pose(x, y, yaw, z=115.0):
    return EgoPose(0, np.array([x, y, z]), np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]))


@pytest.fixture(scope="module")
def smap(tmp_path_factory):
    path = write_osm(tmp_path_factory.mktemp("sdmap") / "Karlsruhe.osm")
    return SDMap(path, ORIGIN, city="Karlsruhe", cache_dir=tmp_path_factory.mktemp("cache"))


def test_to_sdtagnet(smap):
    pose = _pose(200.0, 200.0, EAST)
    d = to_sdtagnet(smap, pose, Region(30, 30, 15, 15))  # x 170..230, y 185..215
    assert tuple(d) == OSM_ANNOTATION_KEYS
    tags = d["osm_map_ways_tags"]
    assert any(t.startswith("highway: primary, name: Kaiserstraße, ") for t in tags)
    assert d["osm_map_nodes_tags"] == ["highway: crossing, crossing: traffic_signals, "]
    assert d["osm_map_nodes_pts"].shape[1] == 3
    assert np.allclose(d["osm_map_nodes_pts"][:, 2], -2.1)  # the converter's road height
    # the bus route has members outside the patch (node 3, way 12): left out
    assert not any("route: bus" in t for t in d["osm_map_relations_tags"])
    big = to_sdtagnet(smap, _pose(300.0, 250.0, NORTH), Region(260, 260, 260, 260))
    (k,) = [i for i, t in enumerate(big["osm_map_relations_tags"]) if "route: bus" in t]
    assert big["osm_map_relations_way_member_tags"][k] == ["type: way, role: , "] * 2
    assert big["osm_map_relations_node_member_tags"][k] == ["type: node, role: stop, "]
    way_ids = [i for i, t in enumerate(big["osm_map_ways_tags"]) if "Kaiserstraße" in t or "zone:maxspeed" in t]
    assert big["osm_map_relations_way_member_indices"][k] == way_ids
    relevant = to_sdtagnet(smap, pose, Region(30, 30, 15, 15), relevant_tags_only=True)
    assert not any("name:" in t for t in relevant["osm_map_ways_tags"])
    assert tags_to_text({"name": "x", "maxspeed": "50", "source:maxspeed": "DE:urban"}, True) == "maxspeed: 50, "


def test_empty_patch(smap):
    d = to_sdtagnet(smap, _pose(80_000.0, 80_000.0, EAST), Region(30, 30, 15, 15))
    assert set(d) == set(OSM_ANNOTATION_KEYS)
    assert d["osm_map_nodes_pts"].shape == (0, 3) and all(d[k] == [] for k in OSM_ANNOTATION_KEYS[1:])
