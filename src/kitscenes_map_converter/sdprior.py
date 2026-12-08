"""SD-map priors in the info files (``ExportConfig.sd_prior``).

``sdtagnet``: the 11 ``osm_map_*`` annotation keys of SDTagNet's KITScenes converter
(``tools/sdtagnet/custom_ll2_map_converter.py``), from :func:`kitscenes_map_converter.sdtagnet.to_sdtagnet`
(that converter's OpenStreetMap patch query on a ``kitscenes.sdmap.SDMap``): per frame the OSM nodes, ways (pieces inside the ROI),
relations and their member indices, tags as text, in the ego frame. Ways are (k, 3) float64 arrays (that
converter pickled shapely LineStrings; SDTagNet's dataset turns arrays into LineStrings), so the pickles do not
depend on the shapely version.

The snapshot files are those of a release's ``openstreetmap_sd_maps/`` folder (``ExportConfig.sd_maps``, default
``<root>/openstreetmap_sd_maps``): by default each scene's weekly ``<City>_<YYYY>-W<ww>.osm.pbf`` (its recording
week, through the public API; PBF needs pyosmium); for the paper run the ``paper_2026-05-03/<City>.osm`` (XML,
the files of SDTagNet's paper run). One parsed map per file and process; the API caches the parse on disk
(``$KITSCENES_CACHE/sdmap``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from kitscenes_map_converter.config import ExportConfig
from kitscenes_map_converter.sdtagnet import to_sdtagnet

SD_MAPS_DIR = "openstreetmap_sd_maps"

_MAPS: Dict[tuple, Any] = {}


def sd_maps_folder(root: str, cfg: ExportConfig) -> Path:
    """The folder with the SD snapshots: ``cfg.sd_maps`` or ``<root>/openstreetmap_sd_maps``."""
    return Path(cfg.sd_maps) if cfg.sd_maps else Path(root) / SD_MAPS_DIR


def scene_sd_map(scene, root: str, cfg: ExportConfig) -> Tuple[str, Any]:
    """``(snapshot name, kitscenes.sdmap.SDMap)`` of *scene* for ``cfg.sd_snapshot``, in the scene's map frame.

    - ``scene`` (default): the scene's recording-week snapshot (``SceneInfo.sd_snapshot``,
      ``<City>_<YYYY>-W<ww>.osm.pbf``), through the public API: ``scene.sd_map`` (``<root>/openstreetmap_sd_maps``)
      or ``scene.load_sd_map(<sd_maps>/<file>)``; with an explicit ``sd_repair_encoding`` an ``SDMap`` of that file.
    - any other name (``paper_2026-05-03``, ``latest``, a week): for reproducing the SDTagNet paper run
      (the 2026-05-03 files) and checks; resolved with the API's private snapshot helpers.

    Raises:
        FileNotFoundError: No such snapshot of the scene's city in the folder.
        ValueError: The scene has no city / no snapshot in the scene table.
    """
    from kitscenes.sdmap import SDMap

    info = scene.info
    city = None if info is None else info.city
    if city is None:
        raise ValueError(f"scene {scene.id} has no city in the scene table: no SD map")
    repair = cfg.repair_encoding
    if cfg.sd_snapshot == "scene":
        name = getattr(info, "sd_snapshot", None)
        if not name:
            raise ValueError(f"scene {scene.id}: the scene table names no SD snapshot (sd_snapshot='scene')")
        if repair == "auto":
            if cfg.sd_maps is None:
                return name, scene.sd_map
            return name, scene.load_sd_map(Path(cfg.sd_maps) / name)
        path = sd_maps_folder(root, cfg) / name
        origin = _origin(scene)
        key = (str(path.resolve()), float(origin.lat), float(origin.lon), repair)
        if key not in _MAPS:
            _MAPS[key] = SDMap(path, origin, city=city, repair_encoding=repair)
        return name, _MAPS[key]
    return _internal_snapshot(scene, city, root, cfg, repair)


def _origin(scene):
    """The origin that places *scene* on its city's SD map: ``maps/origin.json``, or in the test splits (no maps,
    poses in the city frame) the city's origin, as ``scene.sd_map`` places it."""
    from kitscenes.errors import MapUnavailable

    try:
        return scene.origin
    except MapUnavailable:
        place, err = scene._sd_map_place()  # the API's rule for scenes without maps/ (CITY_ORIGINS)
        if err is not None:
            raise err
        return place[0]


def _internal_snapshot(scene, city: str, root: str, cfg: ExportConfig, repair) -> Tuple[str, Any]:
    """A named snapshot through the API's private helpers (the paper's 2026-05-03 files)."""
    from kitscenes.sdmap import SDMap
    from kitscenes.sdmap._files import pick_snapshot, sd_map_files

    folder = sd_maps_folder(root, cfg)
    snapshots = sd_map_files(folder).get(city, {})
    hit = pick_snapshot(snapshots, cfg.sd_snapshot, city)
    if hit is None:
        raise FileNotFoundError(f"no SD snapshot {cfg.sd_snapshot!r} of {city} in {folder} "
                                f"(there: {', '.join(snapshots) or 'none'})")
    name, path = hit
    origin = _origin(scene)
    key = (str(Path(path).resolve()), float(origin.lat), float(origin.lon), repair)
    smap = _MAPS.get(key)
    if smap is None:
        smap = _MAPS[key] = SDMap(path, origin, city=city, repair_encoding=repair)
    return name, smap


def sdtagnet_prior(smap, pose, cfg: ExportConfig, road_height_m: float, lift: float) -> dict:
    """The 11 ``osm_map_*`` keys of one frame: ``to_sdtagnet`` at the frame's (base) pose in ``cfg``'s ROI,
    the SD map *road_height_m* below the base origin, then lifted by *lift* (the road frame: z + road height)."""
    out = to_sdtagnet(smap, pose, cfg.region(), relevant_tags_only=cfg.sd_relevant_tags_only,
                      road_height_m=road_height_m)
    nodes = np.asarray(out["osm_map_nodes_pts"], dtype=np.float64).reshape(-1, 3)
    ways = [np.asarray(w, dtype=np.float64) for w in out["osm_map_ways_pts"]]
    if lift:
        nodes = nodes + np.array([0.0, 0.0, lift])
        ways = [w + np.array([0.0, 0.0, lift]) for w in ways]
    out["osm_map_nodes_pts"] = nodes
    out["osm_map_ways_pts"] = ways
    return out


def is_empty(prior: dict) -> bool:
    """Whether a frame's prior holds no SD element at all (e.g. outside the snapshot's area)."""
    return not (len(prior["osm_map_nodes_pts"]) or prior["osm_map_ways_pts"] or prior["osm_map_relations_tags"])
