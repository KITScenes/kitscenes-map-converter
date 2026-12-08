"""GlobalMapNet's per-city global GT (``<City>_gt.json``) from a KITScenes city map.

Format (GlobalMapNet ``map_utils/nusc_gt_map.py``)::

    {"meta_info": {"map_name": City, "location": City, ...},
     "poses": [],
     "map_elements": [{"category": "road" | "lane" | "ped", "coords": [[x, y], ...],
                       "details": {"score": 1.0, "global_id": "KITSKARB00000017", "map_ids": [...], "key": "ll2:..."}}]}

in the city frame (the local UTM frame of ``maps/origin.json``, which all scenes of a city share, the frame of
the info files' ``e2g_*``), 2D like GlobalMapNet. road = ``boundary`` (DrivableArea), lane = ``divider``,
ped = ``ped_crossing`` (closed rings), the classes of the MapTR preset.

**How the city is chained.** The converter chains lines per submap, and its path enumeration grows too fast
for a whole city in one call (a 1.6 km square needs > 60 GB). So the city is converted in square tiles: every
tile gives the chains of its submap as ordered member IDs (Lanelet2 line strings; a chain that crosses the tile
comes with all its members in the submap). The consecutive member pairs of all tiles form a graph; where tiles
resolved a fork differently a member has more than two neighbours, and only the two links most tiles agree on
are kept. Each connected path (or cycle) is one element; its geometry is its member line strings from the map,
joined end to end (a gap over 1 m starts a new element). Crosswalk rings come from the tiles (the converter's
polygons per crossing, merged crosswalk lanelets), the uncut one (largest area) per crossing.

The per-frame GT of the info files comes from the scene maps with the same converter, so city and frame
elements agree up to how a fork is chained. The test regions are cut out of the city maps (as of the scene
maps): near them both have no map, which is not marked.
"""

from __future__ import annotations

import collections
import math
import time
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from kitscenes_map_converter import geometry
from kitscenes_map_converter.config import GLOBALMAPNET_CATEGORY, ExportConfig

#: Members whose ends are further apart than this (m) are not joined.
MAX_JOIN_GAP_M = 1.0
#: Extra margin (m) around each tile, so that a crosswalk on a tile border is whole in one of the tiles.
TILE_MARGIN_M = 25.0
#: Buffer (m) around the exported scenes' poses for ``city_extent="scenes"`` (covers the 60 x 30 m box and more).
SCENE_BUFFER_M = 100.0
_CATEGORY_CODE = {"road": "RB", "lane": "LD", "ped": "PC"}


def tile_cells(points_xy: np.ndarray, tile: float, buffer: float) -> List[Tuple[int, int]]:
    """Grid cells (of side *tile*, aligned at 0) within *buffer* of any of *points_xy*."""
    cells = set()
    reach = int(math.ceil(buffer / tile))
    for x, y in np.asarray(points_xy, dtype=np.float64).reshape(-1, 2):
        cx, cy = int(math.floor(x / tile)), int(math.floor(y / tile))
        for i in range(cx - reach, cx + reach + 1):
            for j in range(cy - reach, cy + reach + 1):
                # distance from the point to the cell
                dx = max(i * tile - x, 0.0, x - (i + 1) * tile)
                dy = max(j * tile - y, 0.0, y - (j + 1) * tile)
                if dx * dx + dy * dy <= buffer * buffer:
                    cells.add((i, j))
    return sorted(cells)


def chains_from_pairs(nodes: Iterable[int], pair_counts: Dict[Tuple[int, int], int]) -> List[Tuple[List[int], bool]]:
    """Paths and cycles of the member graph: ``[(members in order, closed)]``, deterministic.

    A node keeps its two links with the most votes (ties: the smaller neighbour id); a link stays if both ends
    keep it.
    """
    adj: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
    for (a, b), n in pair_counts.items():
        if a == b:
            continue
        adj[a].append((-n, b))
        adj[b].append((-n, a))
    keep = {v: {b for _, b in sorted(nb)[:2]} for v, nb in adj.items()}
    graph: Dict[int, List[int]] = {v: [] for v in set(nodes) | set(adj)}
    for a, nbs in keep.items():
        for b in nbs:
            if a in keep.get(b, ()) and b not in graph[a]:
                graph[a].append(b)
    for v in graph:
        graph[v].sort()
    seen = set()
    out = []
    for start in sorted(graph):
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in graph[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        ends = sorted(v for v in comp if len(graph[v]) < 2)
        closed = not ends
        first = min(comp) if closed else ends[0]
        path, prev = [first], None
        while True:
            nxt = [w for w in graph[path[-1]] if w != prev and w not in path]
            if not nxt:
                break
            prev = path[-1]
            path.append(nxt[0])
        out.append((path, closed and len(path) > 2))
    return out


def join_members(members: Sequence[int], closed: bool, geometry_of) -> List[Tuple[List[int], np.ndarray]]:
    """The members' line strings joined end to end: ``[(member ids, (N, 2) points)]`` (split at gaps)."""
    segs = [np.asarray(geometry_of(m), dtype=np.float64) for m in members]
    out: List[Tuple[List[int], np.ndarray]] = []
    cur_ids: List[int] = []
    cur: List[np.ndarray] = []

    def flush():
        if cur_ids:
            pts = np.concatenate(cur, axis=0)
            out.append((list(cur_ids), pts))

    for k, (m, seg) in enumerate(zip(members, segs)):
        if len(seg) < 2:
            continue
        if not cur_ids:
            # orient the first member towards the next one
            if k + 1 < len(segs) and len(segs[k + 1]) >= 2:
                nxt = segs[k + 1]
                d_end = min(np.linalg.norm(seg[-1] - nxt[0]), np.linalg.norm(seg[-1] - nxt[-1]))
                d_start = min(np.linalg.norm(seg[0] - nxt[0]), np.linalg.norm(seg[0] - nxt[-1]))
                if d_start < d_end:
                    seg = seg[::-1]
            cur_ids, cur = [m], [seg]
            continue
        end = cur[-1][-1]
        d0, d1 = np.linalg.norm(seg[0] - end), np.linalg.norm(seg[-1] - end)
        if min(d0, d1) > MAX_JOIN_GAP_M:
            flush()
            cur_ids, cur = [m], [seg]
            continue
        if d1 < d0:
            seg = seg[::-1]
        cur_ids.append(m)
        cur.append(seg[1:] if min(d0, d1) < 1e-6 else seg)
    flush()
    if closed and len(out) == 1:
        ids, pts = out[0]
        if np.linalg.norm(pts[0] - pts[-1]) <= MAX_JOIN_GAP_M:
            out[0] = (ids, np.concatenate([pts[:-1], pts[:1]]) if np.linalg.norm(pts[0] - pts[-1]) < 1e-6
                      else np.concatenate([pts, pts[:1]]))
    return out


def city_gt(city: str, city_map, cfg: ExportConfig, extent_xy: np.ndarray, served_scenes: Sequence[str],
            origin: dict, log=print) -> dict:
    """The GlobalMapNet GT of one city.

    Args:
        city: City name (``"Karlsruhe"``).
        city_map: The city's ``kitscenes.map.SceneMap`` in the city frame (``scene.load_map(path)``).
        extent_xy: (N, 2) city-frame points (the exported scenes' poses) for ``city_extent="scenes"``.
        served_scenes: The scenes the file serves (meta only).
        origin: ``{"lat", "lon"}`` of the city frame.
    """
    from kitscenes.map import MAPTR_CLASSES, MLConverter, Region
    from kitscenes.schema import EgoPose

    t0 = time.perf_counter()
    tile = float(cfg.city_tile_m)
    ll = city_map.lanelet_map
    if cfg.city_extent == "full":
        pts = np.array([[p.x, p.y] for p in ll.pointLayer], dtype=np.float64)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        cells = [(i, j) for i in range(int(math.floor(lo[0] / tile)), int(math.floor(hi[0] / tile)) + 1)
                 for j in range(int(math.floor(lo[1] / tile)), int(math.floor(hi[1] / tile)) + 1)]
    else:
        cells = tile_cells(extent_xy, tile, SCENE_BUFFER_M)
    half = tile / 2 + TILE_MARGIN_M
    conv = MLConverter(city_map, grouping="maptr", classes=MAPTR_CLASSES, te_classes={}, crosswalks="polygons",
                       region=Region(half, half, half, half), sampling=None, dims=2)
    pairs: Dict[str, collections.Counter] = {"divider": collections.Counter(), "boundary": collections.Counter()}
    nodes: Dict[str, set] = {"divider": set(), "boundary": set()}
    crossings: Dict[tuple, np.ndarray] = {}
    for n, (i, j) in enumerate(cells):
        cx, cy = (i + 0.5) * tile, (j + 0.5) * tile
        labels = conv(EgoPose(0, np.array([cx, cy, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])))
        for cls in ("divider", "boundary"):
            for ids in labels.line_ids[cls]:
                nodes[cls].update(int(m) for m in ids)
                for a, b in zip(ids[:-1], ids[1:]):
                    pairs[cls][(min(int(a), int(b)), max(int(a), int(b)))] += 1
        for ids, pts in zip(labels.line_ids["ped_crossing"], labels.lines["ped_crossing"]):
            ring = np.asarray(pts, dtype=np.float64)[:, :2] + (cx, cy)
            key = tuple(int(m) for m in ids)
            if key not in crossings or abs(geometry.signed_area(ring)) > abs(geometry.signed_area(crossings[key])):
                crossings[key] = ring
        if (n + 1) % 50 == 0:
            log(f"  {city}: {n + 1}/{len(cells)} tiles")

    def line_xy(m: int) -> np.ndarray:
        return np.array([[p.x, p.y] for p in ll.lineStringLayer[m]], dtype=np.float64)

    elements: Dict[str, List[Tuple[List[int], np.ndarray]]] = {"road": [], "lane": [], "ped": []}
    for cls in ("divider", "boundary"):
        for members, closed in chains_from_pairs(nodes[cls], pairs[cls]):
            elements[GLOBALMAPNET_CATEGORY[cls]] += join_members(members, closed, line_xy)
    elements["ped"] = [(list(k), r) for k, r in sorted(crossings.items())]

    code = "KITS" + city[:2].upper()
    map_elements = []
    for category in ("road", "lane", "ped"):
        items = sorted(elements[category], key=lambda e: (float(e[1].mean(axis=0).sum()), e[0]))
        for idx, (ids, pts) in enumerate(items):
            map_elements.append({
                "category": category,
                "coords": np.round(pts, 3).tolist(),
                "details": {"score": 1.0, "global_id": f"{code}{_CATEGORY_CODE[category]}{idx:08d}",
                            "map_ids": [int(m) for m in ids], "key": "ll2:" + "-".join(str(m) for m in ids) + ":0"},
            })
    counts = {c: len(elements[c]) for c in elements}
    meta = {
        "map_name": city,
        "location": city,
        "dataset": "KITScenes",
        "frame": "city frame: local UTM around the city's maps/origin.json (the frame of the info files' e2g_*)",
        "origin": origin,
        "categories": {"road": "boundary (DrivableArea)", "lane": "divider", "ped": "ped_crossing (closed rings)"},
        "extent": cfg.city_extent,
        "tile_m": tile,
        "tiles": len(cells),
        "scenes": list(served_scenes),
        "note": "map_change scenes are not covered (their maps differ from the city map on purpose); the test "
                "regions are cut out of the city maps, so the GT can be marginally incomplete near them",
        "counts": counts,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return {"meta_info": meta, "poses": [], "map_elements": map_elements}
