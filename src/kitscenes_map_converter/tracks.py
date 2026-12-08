"""ID-based GT tracks: one track per map element over a scene, from the element keys.

An element's identity is its key ``(class, member ids, piece)``: the Lanelet2
IDs of the chain it comes from (with ``chaining="scene"`` the chain is built
once per scene, so the IDs do not change from frame to frame) and, where the
box cuts a chain into pieces, which piece. Piece numbers are only an order
within one frame (a chain cut into two pieces in one frame can be one piece in
the next), so pieces are matched over time by geometry:

- every class has a pool of tracks per scene, each with the member IDs and the
  world-frame geometry (xy) of its last appearance;
- the lines of a frame are assigned to the pool by a Hungarian match whose
  candidates are the tracks with the same member IDs (``exact``, for scene
  chaining) or sharing at least one member ID (``overlap``, for frame
  chaining, where a chain's members can change between frames; more shared
  IDs win first), with the symmetric Chamfer distance (xy, world frame) as
  the tie-break between candidates;
- unmatched lines open new tracks. Tracks are never closed: an element that
  leaves the box and comes back keeps its track (also over gaps of many
  frames).

Track IDs are dense ints per scene and class, in order of first appearance.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from kitscenes_map_converter.geometry import chamfer_xy

_FORBIDDEN = 1e18
_OVERLAP_WEIGHT = 1e9


class TrackAssigner:
    """Assigns track IDs to the lines of consecutive frames of one scene."""

    def __init__(self, mode: str = "exact") -> None:
        if mode not in ("exact", "overlap"):
            raise ValueError("mode must be 'exact' or 'overlap'")
        self.mode = mode
        self._tracks: Dict[str, List[Tuple[tuple, np.ndarray]]] = {}  # class -> [(ids, world xy)] by track id

    def num_tracks(self, cls: str) -> int:
        return len(self._tracks.get(cls, []))

    def update(self, lines: Dict[str, Sequence[Tuple[tuple, np.ndarray]]]) -> Dict[str, List[int]]:
        """Track IDs for one frame.

        Args:
            lines: ``class -> [(member ids, (N, >=2) world-frame points)]``.

        Returns:
            ``class -> [track id]``, index-aligned with *lines*.
        """
        from scipy.optimize import linear_sum_assignment

        out: Dict[str, List[int]] = {}
        for cls, items in lines.items():
            pool = self._tracks.setdefault(cls, [])
            ids_now = [tuple(ids) for ids, _ in items]
            geo_now = [np.asarray(p, dtype=np.float64)[:, :2] for _, p in items]
            result = [-1] * len(items)
            if items and pool:
                cost = np.full((len(items), len(pool)), _FORBIDDEN)
                for i, ids in enumerate(ids_now):
                    s = set(ids)
                    for j, (tids, tgeo) in enumerate(pool):
                        if self.mode == "exact":
                            if ids != tids:
                                continue
                            shared = 0
                        else:
                            shared = len(s.intersection(tids))
                            if shared == 0:
                                continue
                        cost[i, j] = chamfer_xy(geo_now[i], tgeo) - _OVERLAP_WEIGHT * shared
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols):
                    if cost[i, j] < _FORBIDDEN / 2:
                        result[i] = int(j)
            for i in range(len(items)):
                if result[i] < 0:
                    result[i] = len(pool)
                    pool.append((ids_now[i], geo_now[i]))
                else:
                    pool[result[i]] = (ids_now[i], geo_now[i])
            out[cls] = result
        return out


def to_world(points: np.ndarray, T_world_ego: np.ndarray) -> np.ndarray:
    """Ego-frame points (N, 2|3) into the world frame (N, 3); 2D points at z = 0."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape[1] == 2:
        p = np.column_stack([p, np.zeros(len(p))])
    return p @ T_world_ego[:3, :3].T + T_world_ego[:3, 3]


def scene_tracks(frames: Sequence[dict], classes: Sequence[str], mode: str) -> List[Dict[str, List[int]]]:
    """Track IDs of the GT of *frames* (records of one scene, in time order): per frame ``class -> [id]``."""
    assigner = TrackAssigner(mode)
    out = []
    for fr in frames:
        T = fr["T_world_ego"]
        lines = {cls: [(el["ids"], to_world(el["points"], T)) for el in fr["gt"][cls]] for cls in classes}
        out.append(assigner.update(lines))
    return out
