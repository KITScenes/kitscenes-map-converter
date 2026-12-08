"""The SD map around a pose in the format of SDTagNet's KITScenes converter (the 11 ``osm_map_*`` keys).

Reproduces ``osm_parser.OSMMapElements.get_elements_in_patch`` and
``generate_osm_map_info`` of ``tools/sdtagnet/custom_ll2_map_converter.py``
(SDTagNet's KITScenes port) on a ``kitscenes.sdmap.SDMap``, without shapely:

- the patch is the rectangle of the region around the pose, turned by the
  converter's yaw (the first angle of the extrinsic ``"zyx"`` Euler angles of
  the pose's rotation, which differs from ``EgoPose.yaw`` by milliradians
  where the vehicle pitches and rolls);
- ways: every way (any tags) that touches the patch, in file order, cut into
  the pieces inside it; nodes: the nodes inside it, first the node members of
  the relations (in relation order), then every other node with tags;
- relations: those whose members are all in the patch (two passes, member IDs
  compared without their type, as the converter does), with member indices
  into the node and way-piece lists and ``"type: way, role: outer, "`` member strings;
- tags as text ``"k: v, k2: v2, "``, optionally without the converter's
  not-relevant keys (names, refs, sources, ...);
- points in the base frame at the pose, OSM put ``road_height_m`` (the
  converter's 2.1 m) below the base origin, the full rotation applied.

Differences: ways are (k, 3) numpy arrays, not shapely LineStrings
(``shapely.geometry.LineString(a)`` gives those); the first relation pass
skips member relations of the whole map, not of the scene's pre-cut map (the
same result unless a relation has relation members outside the scene); and
an empty node list is a (0, 3) array. Pass an ``SDMap`` made with
``repair_encoding=False`` for the tag text exactly as the converter read it.
"""

from __future__ import annotations

import math
import weakref
from typing import TYPE_CHECKING, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from kitscenes.map import Box
from kitscenes.sdmap.elements import T_base_world

if TYPE_CHECKING:
    from kitscenes.map import Region
    from kitscenes.schema import EgoPose
    from kitscenes.sdmap import SDMap, SDRelation

#: The keys of the converter's output, in its order.
OSM_ANNOTATION_KEYS = (
    "osm_map_nodes_pts",
    "osm_map_nodes_tags",
    "osm_map_ways_pts",
    "osm_map_ways_tags",
    "osm_map_relations_tags",
    "osm_map_relations_node_member_indices",
    "osm_map_relations_way_member_indices",
    "osm_map_relations_relation_member_indices",
    "osm_map_relations_node_member_tags",
    "osm_map_relations_way_member_tags",
    "osm_map_relations_relation_member_tags",
)

#: The converter's ``BASE_HEIGHT_ABOVE_ROAD_M``: how far below the base origin it puts OSM (the API measures
#: 2.04-2.055 m, ``Scene.road_height_m``).
SDTAGNET_ROAD_HEIGHT_M = 2.1

# SDTagNet's NOT_RELEVANT_KEYS (tools/sdtagnet/osm_parser.py), as Python evaluates that literal: two missing
# commas join "lojic" "geobase" and "naptan" "mvdgis" into one string each.
NOT_RELEVANT_KEYS = frozenset({
    'addr', 'comment', 'contact', 'source', 'name', 'tiger', 'ref', 'created_by', 'nysgissam', 'wikidata',
    'operator', 'lacounty', 'osak', 'source_ref', 'nhd', 'admin_level', 'wikipedia', 'yh', 'gnis', 'at_bev',
    'mml', 'postal_code', 'raba', 'nycdoitt', 'maaamet', 'pmfsefin', 'old_name', 'official_name', 'chicago',
    'linz', 'it', 'destination', 'date', 'lojicgeobase', 'mapillary', 'clc', 'ssr', 'unsigned_ref',
    'naptanmvdgis', 'linz2osm', 'gns', 'note', 'metcouncil', 'url', 'route_ref', 'gtfs', 'uic', 'attribution',
    'ts', 'id', 'survey', 'stif', 'network', 'naptan', 'location', 'tmc', 'fixme', 'wabe', 'object',
    'description', 'check_date', 'tec', 'qroti', 'dcgis', 'website', 'short_name', 'image', 'NaPTANAreaCode',
    'vrs', 'cxx', 'in', 'code', 'massgis', 'original_osm_id', 'bbr', 'shape', 'lnam', 'redwood_city_ca',
    'email', 'KSJ2', 'canvec', 'uuid', 'sorting_name', 'phone', 'inegi', 'ine', 'brand', 'cesena', 'geobase',
    'mobile', 'strazakosm', 'ipp', 'fhrs', 'alt_name', 'old_street', 'ksj2', 'unocha', 'wikimedia_commons',
    'lojic', 'brn', 'fid', 'notas', 'fax', 'sangis', 'okato', 'nhd-shp', 'surrey', 'statscan', 'panoramax',
})


def _not_relevant(key: str) -> bool:
    parts = key.split(":") if ":" in key else key.split("_") if "_" in key else [key]
    return any(p.lower() in NOT_RELEVANT_KEYS for p in parts)


def tags_to_text(tags: Mapping[str, str], relevant_only: bool = False) -> str:
    """Tags as SDTagNet's text: ``"k: v, k2: v2, "`` in tag order, optionally without the not-relevant keys."""
    return "".join(f"{k}: {v}, " for k, v in tags.items() if not (relevant_only and _not_relevant(k)))


def sdtagnet_patch(pose: "EgoPose", region: "Region") -> Box:
    """The converter's patch: the region's rectangle around the pose, turned by the converter's yaw."""
    yaw = float(Rotation.from_quat(pose.quat).as_euler("zyx")[0])
    cx, cy = region.centre
    c, s = math.cos(yaw), math.sin(yaw)
    centre = (float(pose.xyz[0]) + c * cx - s * cy, float(pose.xyz[1]) + s * cx + c * cy)
    half_l, half_w = region.half_extents
    return Box(centre, yaw, half_l, half_l, half_w, half_w)


class _Relations:
    """The relations of one SD map, indexed for the patch query (built once per map)."""

    def __init__(self, sd_map: "SDMap") -> None:
        self.relations: list["SDRelation"] = sd_map.relations()
        self.ids = {r.id for r in self.relations}
        #: member OSM id (any member type) -> positions of the relations with it
        self.by_member: dict[int, list[int]] = {}
        #: positions of the relations without node or way members
        self.relation_only: list[int] = []
        for k, r in enumerate(self.relations):
            for ref in r.member_ids:
                found = self.by_member.setdefault(ref, [])
                if not found or found[-1] != k:
                    found.append(k)
            if not any(t in ("node", "way") for t in r.member_types):
                self.relation_only.append(k)

    def candidates(self, ids: set[int]) -> list[int]:
        out = set(self.relation_only)
        for i in ids:
            out.update(self.by_member.get(i, ()))
        return sorted(out)


_relations: "weakref.WeakKeyDictionary[SDMap, _Relations]" = weakref.WeakKeyDictionary()


def to_sdtagnet(sd_map: "SDMap", pose: "EgoPose", region: "Region", *, relevant_tags_only: bool = False,
                road_height_m: float = SDTAGNET_ROAD_HEIGHT_M) -> dict:
    """The 11 ``osm_map_*`` keys of SDTagNet's converter for *pose* (see the module docs).

    Args:
        sd_map: The scene's SD map (``scene.sd_map``).
        pose: The frame's pose (map frame).
        region: The label region, e.g. ``Region(60, 60, 30, 30)`` for the
            converter's ``--pc-range -60 -30 -5 60 30 3``.
        relevant_tags_only: The converter's ``--remove-not-relevant-keys``.
        road_height_m: Height of the base origin above the road (the converter's 2.1 m).

    Returns:
        ``{key: value}`` with every key of :data:`OSM_ANNOTATION_KEYS`; empty
        lists (and a (0, 3) node array) where the patch holds nothing, e.g.
        outside the snapshot's area.
    """
    patch = sdtagnet_patch(pose, region)

    # ways touching the patch (file order) and their pieces; all nodes inside the patch (file order)
    touching = sd_map.elements(patch, nodes="all", clip=False)
    ways_patch_ids = set(touching.way_ids.tolist())
    cut = sd_map.elements(patch, nodes="none")
    piece_ids: list[int] = []
    pieces: list[np.ndarray] = []
    piece_tags: list[str] = []
    for way_id, points, tags in zip(cut.way_ids.tolist(), cut.way_points, cut.way_tags):
        if not piece_ids or piece_ids[-1] != way_id:
            text = tags_to_text(tags, relevant_tags_only)
        piece_ids.append(way_id)
        pieces.append(points[:, :2])
        piece_tags.append(text)
    node_ids = touching.node_ids.tolist()
    node_index = {i: k for k, i in enumerate(node_ids)}
    node_set = set(node_ids)

    # relations whose members are all in the patch (two passes, member IDs without type)
    index = _relations.get(sd_map)
    if index is None:
        index = _relations[sd_map] = _Relations(sd_map)
    relations = index.relations

    def all_in(r: int, rel_ids: set[int], second: bool) -> bool:
        for ref in relations[r].member_ids:
            if not second and ref in rel_ids:
                continue
            if ref not in ways_patch_ids and ref not in node_set and (not second or ref not in rel_ids):
                return False
        return True

    candidates = index.candidates(ways_patch_ids | node_set)
    first = {relations[r].id for r in candidates if all_in(r, index.ids, False)}
    rels = [relations[r] for r in candidates if first and all_in(r, first, True)]
    rel_index = {r.id: k for k, r in enumerate(rels)}

    used_nodes: list[int] = []  # positions in node_ids
    used_tags: list[str] = []
    node_members, way_members, rel_members = [], [], []
    node_member_tags, way_member_tags, rel_member_tags = [], [], []
    for rel in rels:
        nm, wm, rm, nt, wt, rt = [], [], [], [], [], []
        for kind, ref, role in zip(rel.member_types, rel.member_ids, rel.member_roles):
            text = f"type: {kind}, role: {role}, "
            if kind == "node":
                k = node_index.get(ref)
                if k is None:
                    continue
                used_nodes.append(k)
                used_tags.append(tags_to_text(touching.node_tags[k], relevant_tags_only))
                nm.append(len(used_nodes) - 1)
                nt.append(text)
            elif kind == "way":
                found = [i for i, w in enumerate(piece_ids) if w == ref]
                wm.extend(found)
                wt.extend(text for _ in found)
            else:
                k = rel_index.get(ref)
                if k is None:
                    continue
                rm.append(k)
                rt.append(text)
        node_members.append(nm)
        way_members.append(wm)
        rel_members.append(rm)
        node_member_tags.append(nt)
        way_member_tags.append(wt)
        rel_member_tags.append(rt)
    seen = set(used_nodes)
    for k, tags in enumerate(touching.node_tags):
        if k not in seen and tags:
            used_nodes.append(k)
            used_tags.append(tags_to_text(tags, relevant_tags_only))

    T = T_base_world(pose)
    z = float(pose.xyz[2]) - road_height_m

    def ego(p: np.ndarray) -> np.ndarray:
        q = np.column_stack([p[:, :2], np.full(len(p), z)])
        return q @ T[:3, :3].T + T[:3, 3]

    nodes_xy = touching.node_points[np.asarray(used_nodes, dtype=np.int64), :2] if used_nodes else np.zeros((0, 2))
    return {
        "osm_map_nodes_pts": ego(nodes_xy) if len(nodes_xy) else np.zeros((0, 3)),
        "osm_map_nodes_tags": used_tags,
        "osm_map_ways_pts": [ego(p) for p in pieces],
        "osm_map_ways_tags": piece_tags,
        "osm_map_relations_tags": [tags_to_text(r.tags, relevant_tags_only) for r in rels],
        "osm_map_relations_node_member_indices": node_members,
        "osm_map_relations_way_member_indices": way_members,
        "osm_map_relations_relation_member_indices": rel_members,
        "osm_map_relations_node_member_tags": node_member_tags,
        "osm_map_relations_way_member_tags": way_member_tags,
        "osm_map_relations_relation_member_tags": rel_member_tags,
    }
