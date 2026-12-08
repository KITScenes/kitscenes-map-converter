"""M3TR's HD-map masking (``ExportConfig.masked_elements``), as SDTagNet's KITScenes converter writes it.

Per sample, for every annotation key of a converter grouping (line types and ``te_`` + traffic element types):
``<key>_masked_indices`` (int array: positions in ``annotation[key]``) and ``<key>_masked`` (bool array, one per
element). Masked elements are the ones a model has to complete; unmasked ones are its HD-map prior (M3TR). Modes
(the first entry of *masked_elements*):

- ``all``: every element, lines and traffic elements.
- ``ego_lane``: the line elements chained from a lanelet on the ego lane: the lanelets of the compound centerlines
  through the ego lanelet (matched at the pose, ``lanelet2.matching``, 3 m) in the converter's map data.
- ``ego_road``: the same for every lanelet of the ego road (left / right neighbours and adjacent lanelets of the
  vehicle routing graph, Germany), and the road of each lanelet on those paths.
- ``random``: one entry of :data:`RANDOM_MASKING_LIST` per frame (SDTagNet's converter draws it unseeded; here it is
  seeded by the frame token, so a rerun gives the same masks).
- ``random_whole_dataset``: one sample per entry of :data:`RANDOM_MASKING_LIST`, in that order.
- otherwise: a list of converter type names (``Solid``, ``TSStop``) or annotation keys (``solid``, ``te_ts_stop``),
  each masked as a whole.

An element belongs to a lanelet when one of the line strings it was chained from lists it (the converter's
``pointMatrixCpdLineStrings(type, row).features[*].laneletIDs``); the API's labels are matched to the converter's
rows by their member ids. Traffic elements are only masked by ``all`` and by type.
"""

from __future__ import annotations

import logging
import random
import zlib
from copy import deepcopy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kitscenes_map_converter.config import ExportConfig, type_key

_log = logging.getLogger(__name__)

#: SDTagNet's converter's random masking presets (``LineStringType`` names; ``ego_lane`` / ``ego_road`` modes).
RANDOM_MASKING_LIST = [
    ["ego_lane"],
    ["ego_road"],
    ["Centerline"],
    ["Solid", "Dashed"],
    ["RoadBorder", "Dashed", "Solid"],
    ["Centerline", "Dashed", "Solid"],
    ["RoadBorder", "Centerline", "Dashed", "Solid"],
]
#: Names SDTagNet's converter accepts without a warning although no key has them.
_SILENT = ("boundary", "ped_crossing")


class SceneMasking:
    """The masks of the frames of one scene (lanelet map, routing graph, ego matching)."""

    def __init__(self, scene, conv, cfg: ExportConfig) -> None:
        from kitscenes.map import TE_TYPES

        self.conv = conv
        self.cfg = cfg
        self.lanelet_map = scene.map.lanelet_map
        self._graph = None
        self.line_keys = [(t, type_key(t)) for t in cfg.line_types]
        self.te_keys = [(t, "te_" + type_key(t)) for t in TE_TYPES]

    # ------------------------------------------------------------------ lanelet2
    def graph(self):
        """The vehicle routing graph of SDTagNet's converter (Germany), built on first use (``ego_road``)."""
        if self._graph is None:
            import lanelet2 as ll2

            rules = ll2.traffic_rules.create(ll2.traffic_rules.Locations.Germany,
                                             ll2.traffic_rules.Participants.Vehicle)
            self._graph = ll2.routing.RoutingGraph(self.lanelet_map, rules)
        return self._graph

    def ego_lanelet(self, x: float, y: float, yaw: float):
        import lanelet2 as ll2

        obj = ll2.matching.ObjectWithCovariance2d(1, ll2.matching.Pose2d(x, y, yaw), [],
                                                  ll2.matching.PositionCovariance2d(1, 1, 0.1), 2)
        matches = ll2.matching.getProbabilisticMatches(self.lanelet_map, obj, 3.0)
        return matches[0].lanelet if len(matches) else None

    @staticmethod
    def path_lanelets(ll_id: int, data, out: Optional[dict] = None) -> dict:
        """The lanelets of the compound centerlines through *ll_id* (``associatedCpdLineStringsOfType``)."""
        from lanelet2.ml_converter import LineStringType

        out = {} if out is None else out
        for cpd in data.associatedCpdLineStringsOfType(ll_id, LineStringType.Centerline):
            for feature in cpd.features:
                for lid in feature.laneletIDs:
                    out[int(lid)] = True
        return out

    def road_lanelets(self, lanelet) -> List[int]:
        """The lanelet and its left / right neighbours and adjacent lanelets, walked outwards."""
        graph = self.graph()
        out = [lanelet.id]
        for side, adjacent in (("left", "adjacentLeft"), ("right", "adjacentRight")):
            step, adj = getattr(graph, side), getattr(graph, adjacent)
            nxt, nxt_adj = step(lanelet), adj(lanelet)
            while nxt is not None or nxt_adj is not None:
                if nxt is not None:
                    out.append(nxt.id)
                    nxt_adj, nxt = adj(nxt), step(nxt)
                else:
                    out.append(nxt_adj.id)
                    nxt, nxt_adj = step(nxt_adj), adj(nxt_adj)
        return out

    # ------------------------------------------------------------------ masks
    def frame_masks(self, frame, labels, anno: dict) -> List[Tuple[Tuple[str, ...], dict]]:
        """``[(spec, mask keys)]`` of one frame, one per variant (:meth:`ExportConfig.mask_specs`; ``random``: the
        drawn entry)."""
        from scipy.spatial.transform import Rotation

        data = None
        assoc = None
        T = np.asarray(frame.T_world_base, dtype=np.float64)
        yaw = float(Rotation.from_matrix(T[:3, :3]).as_euler("zyx")[0])
        out = []
        for spec in self.cfg.mask_specs():
            if "random" in spec:
                rng = random.Random(zlib.crc32(frame.token.encode()))
                spec = tuple(rng.choice(RANDOM_MASKING_LIST))
            if spec[0] in ("ego_lane", "ego_road") and data is None:
                data = self.conv.map_data(frame.pose)  # the converter's MapData of this pose (after conv(pose))
                assoc = self.association(data, labels, anno)
            out.append((tuple(spec), self.masks(spec, anno, data, assoc, (float(T[0, 3]), float(T[1, 3]), yaw))))
        return out

    def association(self, data, labels, anno: dict) -> Dict[int, set]:
        """``{lanelet id: {(key, position)}}`` of the line elements of *anno*."""
        from lanelet2.ml_converter import LineStringType

        tensor = data.getTensorInstanceData(False, not isinstance(self.conv.chaining, str))
        lanelets_of: Dict[tuple, set] = {}
        for ls_type in LineStringType.values.values():
            name = str(ls_type)
            for row in range(len(tensor.compoundLineStringsOfType(ls_type))):
                cpd = tensor.pointMatrixCpdLineStrings(ls_type, row)
                ids = tuple(int(f.mapID) for f in cpd.features)
                lanelets_of.setdefault((name, ids), set()).update(int(l) for f in cpd.features for l in f.laneletIDs)
        assoc: Dict[int, set] = {}
        for t, key in self.line_keys:
            for pos, idx in enumerate(anno.get(key + "_map_data_idx", [])):
                for lid in lanelets_of.get((t, labels.line_ids[t][idx]), ()):
                    assoc.setdefault(lid, set()).add((key, pos))
        return assoc

    def masks(self, spec: Sequence[str], anno: dict, data, assoc, map_pose) -> dict:
        keys = self.line_keys + self.te_keys
        marked: Dict[str, set] = {key: set() for _, key in keys}
        if spec[0] == "all":
            for _, key in keys:
                marked[key] = set(range(len(anno[key])))
        elif spec[0] in ("ego_lane", "ego_road"):
            ego = self.ego_lanelet(*map_pose)
            if ego is None:
                _log.warning("no lanelet matches the pose for %s masking; nothing masked", spec[0])
            else:
                if spec[0] == "ego_lane":
                    lanelets = self.path_lanelets(ego.id, data)
                else:
                    lanelets = {}
                    for lid in self.road_lanelets(ego):
                        self.path_lanelets(lid, data, lanelets)
                    for lid in deepcopy(lanelets):
                        for rid in self.road_lanelets(self.lanelet_map.laneletLayer[lid]):
                            lanelets[rid] = True
                for lid in lanelets:
                    for key, pos in assoc.get(int(lid), ()):
                        marked[key].add(pos)
        else:
            for name in spec:
                hit = [key for t, key in keys if name in (t, key)]
                if hit:
                    marked[hit[0]] = set(range(len(anno[hit[0]])))
                elif name not in _SILENT:
                    _log.warning("unknown mask element type %r", name)
        out = {}
        for _, key in keys:
            idx = np.array(sorted(marked[key]), dtype=np.int64)
            mask = np.zeros(len(anno[key]), dtype=bool)
            mask[idx] = True
            out[key + "_masked_indices"] = idx
            out[key + "_masked"] = mask
        return out

