"""Per-scene work: the frames of a scene with poses, cameras and map GT in the ego frame.

Everything here is computed once per scene and shared by all writers, so the
MapTRv2 infos, the StreamMapNet-style infos, the kitscenes-map-eval GT and the
tracks hold the same GT.

- **Ego frame** (``ExportConfig.frame``): ``road`` (default), the vehicle base
  frame moved down onto the road by ``scene.road_height_m`` (x forward, y
  left, z up, the road at z ~ 0, like the AV2 and nuScenes ego frames), or
  ``base``. ``T_world_ego`` = ``frame.T_world_road`` / ``frame.T_world_base``
  (local UTM of the city map); ``T_cam_ego`` = ``camera.T_sensor_base @
  T_base_ego`` (OpenCV camera axes); ``K`` at full resolution (the release calibration,
  ``scene.files.rig_original``, also in a downscaled copy).
- Images are referenced by (split, scene id, frame index, camera).
- GT, ``maptr`` grouping (:func:`benchmark_gt`): ``MapLabelSpec.maptr().labels(frame, frame=...)``, the
  labels a kitscenes sample holds (cut exactly to the ROI in the ego frame's
  x-y, crosswalk rings clipped and closed, lifted in the road frame).
- GT, converter groupings (:func:`grouping_annotation`): MapQR's annotation
  layout, in the converter's region.
- SD-map prior (``ExportConfig.sd_prior``, :mod:`kitscenes_map_converter.sdprior`): per frame, kept next to
  the GT (``frame["sd"]``); the MapTRv2 infos put it into ``annotation``.
"""

from __future__ import annotations

import os
import time
import warnings
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np

from kitscenes_map_converter.config import ExportConfig

_DATASETS: Dict[str, Any] = {}


def open_dataset(root: str, use_imu: bool = True):
    """``kitscenes.open(root, use_imu=...)``, once per process and setting."""
    key = (root, bool(use_imu))
    ds = _DATASETS.get(key)
    if ds is None:
        import kitscenes

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = kitscenes.open(root, use_imu=bool(use_imu))
        _DATASETS[key] = ds
    return ds


def api_version() -> Optional[str]:
    """The kitscenes API's version as its source says (``kitscenes.__version__``), not the installed
    distribution's metadata (an editable install keeps the version it was installed with)."""
    import kitscenes

    return getattr(kitscenes, "__version__", None)


def lanelet2_version() -> Optional[str]:
    """The installed lanelet2 build (e.g. ``1.2.3+kitscenes4``), None without one."""
    import importlib.metadata as md

    try:
        return md.version("lanelet2")
    except md.PackageNotFoundError:
        return None


#: The release manifest (one row per archive with its SHA-256), relative to the dataset root.
DATASET_MANIFEST = "data/sequence_archives.csv"


def dataset_info(root: str, split_definition: Optional[dict] = None) -> dict:
    """Which release the export was made from: the split definition (``{"name", "id"}``; None: the default's), API
    version and, if the root has the release manifest (``data/sequence_archives.csv``; zip copies, not every
    extracted copy), its SHA-256."""
    import hashlib

    if split_definition is None:
        from kitscenes.splits import default_split

        default = default_split()
        split_definition = {"name": default.name, "id": default.id}

    path = os.path.join(root, DATASET_MANIFEST)
    sha = None
    if os.path.isfile(path):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        sha = h.hexdigest()
    return {"split_definition": dict(split_definition), "kitscenes_api": api_version(),
            "dataset_manifest": DATASET_MANIFEST, "dataset_manifest_sha256": sha}


def element_key(ids, piece: int) -> str:
    """The string form of an element key ``(member ids, piece)``: ``"ll2:<id>-<id>-...:<piece>"``."""
    return "ll2:" + "-".join(str(int(i)) for i in ids) + f":{int(piece)}"


#: Default of ``ExportConfig.min_element_length``: lines and traffic elements of a converter grouping shorter than
#: this (m) are left out (slivers where the converter's region cuts an element; MapQR's converter).
MIN_ELEMENT_LENGTH = 0.05
#: Vertices with a coordinate at least this large are the map's no-value marker (float32's lowest, ~-3.4e38, of
#: unlifted nodes, spread over x, y, z by the rotation): dropped before resampling, like non-finite ones.
SENTINEL_ABS = 1e30


def _elements(c: dict) -> List[dict]:
    """``[{"points" float32 (N, D), "ids", "piece"}]`` of one class of ``MapLabelSpec.labels``."""
    points = np.split(c["xyz"], np.cumsum(c["length"])[:-1]) if len(c["length"]) else []
    ids = np.split(c["ids"], np.cumsum(c["num_ids"])[:-1]) if len(c["num_ids"]) else []
    return [{"points": p, "ids": tuple(int(i) for i in m), "piece": int(k)} for p, m, k in zip(points, ids, c["piece"])]


def benchmark_gt(spec, frame, cfg: ExportConfig, converters) -> tuple:
    """``({class: elements}, lanes)`` of *frame* from ``spec.labels``; *lanes* ``{"segments": elements,
    "lane_to_lane": (E, 2) int64}`` with ``cfg.lane_segments``, else None."""
    labels = spec.labels(frame, frame=cfg.frame, converters=converters)
    gt = {cls: _elements(labels["lines"][cls]) for cls in cfg.classes}
    lanes = None
    if cfg.lane_segments:
        lanes = {"segments": _elements(labels["lane_segments"]), "lane_to_lane": labels["topology"]["lane_to_lane"]}
    return gt, lanes


def grouping_annotation(labels, cfg: ExportConfig, lift) -> tuple:
    """MapQR's annotation of one frame from converter-grouping *labels* (map vertices), and the vertices dropped
    as the map's no-value marker (``[{"key", "element", "points_dropped", "points_kept"}]``).

    Per line type and ``te_`` + traffic element type (:func:`config.type_key`): (N, 3) float64 arrays and
    ``<key>_map_data_idx`` (the element's index among the API's labels of its type, ``labels.lines[type]``);
    ``te_to_te_edges`` ``(src_key, src_idx, tgt_key, tgt_idx)`` and ``te_to_centerline_edges`` ``(te_key, te_idx,
    centerline_idx)``, indices into the lists. Vertices that are the map's no-value marker or not finite are
    dropped first, then entries with < 2 vertices or shorter than ``cfg.min_element_length``; the rest are
    resampled (``cfg.sampling``, traffic elements ``cfg.te_sampling``) and moved by *lift* (a number: z; or a
    (3,) offset, e.g. the flat map's). An edge to a dropped piece goes to the first kept piece of the same element
    (layout ``afmn``: the edge is dropped, as AFMN's converter did).
    """
    from kitscenes.map import TE_TYPES
    from kitscenes.map.sampling import resample

    from kitscenes_map_converter.config import type_key

    offset = np.zeros(3) if np.ndim(lift) == 0 else np.asarray(lift, dtype=np.float64)
    if np.ndim(lift) == 0:
        offset[2] = float(lift)
    anno: dict = {}
    position, by_element = {}, {}
    sentinels: list = []
    remap = cfg.layout != "afmn"

    def add(key, arrays, ids, sampling):
        anno[key], anno[key + "_map_data_idx"] = [], []
        for row, pts in enumerate(arrays):
            pts = np.asarray(pts, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                bad = ~np.isfinite(pts).all(axis=1) | (np.abs(pts) >= SENTINEL_ABS).any(axis=1)
            if bad.any():
                sentinels.append({"key": key, "element": row, "points_dropped": int(bad.sum()),
                                  "points_kept": int((~bad).sum())})
                pts = pts[~bad]
            if len(pts) < 2:
                continue
            length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
            if length < cfg.min_element_length or length <= 0:
                continue
            pts = resample(pts, sampling)
            if offset.any() and pts.shape[1] == 3:
                pts = pts + offset
            position[(key, row)] = len(anno[key])
            by_element.setdefault((key, ids[row]), len(anno[key]))
            anno[key].append(pts)
            anno[key + "_map_data_idx"].append(row)

    for t in cfg.line_types:
        add(type_key(t), labels.lines[t], labels.line_ids[t], cfg.points)
    for t in TE_TYPES:
        add("te_" + type_key(t), labels.traffic_elements[t], labels.traffic_element_ids[t], cfg.te_points)

    def pos(key, row, ids):
        p = position.get((key, row))
        if p is None and remap and row < len(ids):
            return by_element.get((key, ids[row]))
        return p

    anno["te_to_te_edges"], anno["te_to_centerline_edges"] = [], []
    for a, i, b, j in labels.te_to_te:
        ka, kb = "te_" + type_key(a), "te_" + type_key(b)
        pa, pb = pos(ka, int(i), labels.traffic_element_ids[a]), pos(kb, int(j), labels.traffic_element_ids[b])
        if pa is not None and pb is not None:
            anno["te_to_te_edges"].append((ka, pa, kb, pb))
    for t, i, j in labels.te_to_centerline:
        kt = "te_" + type_key(t)
        if "Centerline" not in labels.line_ids:
            continue
        pt, pc = pos(kt, int(i), labels.traffic_element_ids[t]), pos("centerline", int(j), labels.line_ids["Centerline"])
        if pt is not None and pc is not None:
            anno["te_to_centerline_edges"].append((kt, pt, pc))
    return anno, sentinels


def _frame_indices(scene, cameras, max_frames: Optional[int] = None, frame_step: int = 1) -> tuple:
    """Frames with every camera and a pose (below *max_frames*, every *frame_step*-th by index); and why others
    (of those) were left out."""
    n = scene.num_frames if max_frames is None else min(scene.num_frames, max_frames)
    keep = set(range(0, n, frame_step))
    reasons: Counter = Counter()
    for cam in cameras:
        present = set(int(i) for i in scene.frame_indices(cam).tolist() if i < n and i % frame_step == 0)
        missing = keep - present
        if missing:
            reasons[f"no {cam}"] += len(missing)
        keep &= present
    out = []
    for i in sorted(keep):
        if scene.availability("pose", i).name != "PRESENT":
            reasons["no pose"] += 1
            continue
        out.append(i)
    return out, reasons


def flat_pose(pose, T_world_base: np.ndarray, height: float) -> tuple:
    """``(EgoPose, T_world_base)`` with the position's z replaced by *height* (the map flattened to z = 0)."""
    import dataclasses

    T = np.array(T_world_base, dtype=np.float64)
    T[2, 3] = float(height)
    xyz = np.array(pose.xyz, dtype=np.float64)
    xyz[2] = float(height)
    return dataclasses.replace(pose, xyz=xyz), T


def empty_gt(cfg: ExportConfig) -> tuple:
    """``(gt, lanes)`` of a frame without labels (test infos): every class key with no element (converter
    groupings: also the ``_map_data_idx`` lists and the edge lists), lanes empty with ``cfg.lane_segments``."""
    if cfg.benchmark_labels:
        lanes = ({"segments": [], "lane_to_lane": np.zeros((0, 2), dtype=np.int64)} if cfg.lane_segments else None)
        return {cls: [] for cls in cfg.classes}, lanes
    gt: dict = {}
    for key in cfg.classes:
        gt[key], gt[key + "_map_data_idx"] = [], []
    gt["te_to_te_edges"], gt["te_to_centerline_edges"] = [], []
    return gt, None


def check_recipe(cfg: ExportConfig, scene=None) -> None:
    """The API's check of the label recipe (``kitscenes.map.check_label_recipe``): the lanelet2 build, and with
    *scene* its ego motion. ValueError without an API that knows label recipes (only for ``paper-v2.0.0``)."""
    try:
        from kitscenes.map import check_label_recipe
    except ImportError:
        if cfg.labels != "default":
            raise ValueError(f"labels={cfg.labels!r} needs a kitscenes API with label recipes "
                             "(kitscenes.map.LABEL_RECIPES, check_label_recipe)") from None
        return
    check_label_recipe(cfg.labels, scene)


def ego_motion_source(scene) -> str:
    """``"imu"``, ``"poses"`` or ``"none"``: where the scene's ego motion comes from (``scene.ego_motion``)."""
    em = getattr(scene, "ego_motion", None)
    source = getattr(em, "source", "poses") if em is not None else "poses"
    return source or "none"


def camera_records(scene, cameras, T_base_ego: np.ndarray) -> dict:
    """``{camera: {K, T_cam_ego, width, height}}`` from the release calibration (``scene.files.rig_original``): K
    and the image size at the release's resolution, also in a copy whose images were downscaled (``kitscenes
    transcode``, ``kitscenes download --images half``; there ``scene.rig`` is scaled to the stored images). So the
    infos are the same for the release and every downscaled copy; the loaders scale K with the image they decode."""
    rig = scene.files.rig_original
    cams = {}
    for cam in cameras:
        c = rig.cameras[cam]
        cams[cam] = {
            "K": np.asarray(c.K, dtype=np.float64),
            "T_cam_ego": np.asarray(c.T_sensor_base, dtype=np.float64) @ T_base_ego,
            "width": int(c.image_size[0]),
            "height": int(c.image_size[1]),
        }
    return cams


def build_scene(root: str, scene_id: str, output_split: str, cfg: ExportConfig) -> dict:
    """Frames, cameras and GT of one scene (plain data, picklable).

    A scene of a split without maps (``config.TEST_SPLITS``) gets the frames with every non-GT field and empty
    GT (``has_labels`` False); the SD prior is computed as for the other splits.
    """
    from kitscenes import invert_transform

    t_start = time.perf_counter()
    ds = open_dataset(root, cfg.imu)
    scene = ds.scene(scene_id)
    info = scene.info
    split_info = scene.split_info
    has_labels = split_info is None or bool(split_info.has_maps)
    if has_labels:
        check_recipe(cfg, scene)
    cameras = tuple(cfg.cameras)
    road = cfg.frame == "road"
    T_base_ego = invert_transform(scene.T_road_base) if road else np.eye(4)
    cams = camera_records(scene, cameras, T_base_ego)
    spec = cfg.label_spec() if has_labels else None
    conv = None if (cfg.benchmark_labels or not has_labels) else spec.converter(scene)
    converters = OrderedDict()
    lift = scene.road_height_m if road and cfg.dims == 3 else 0.0
    sd_map, sd_snapshot, sd_empty = None, None, 0
    if cfg.sd_prior is not None:
        from kitscenes_map_converter.sdprior import scene_sd_map

        sd_snapshot, sd_map = scene_sd_map(scene, root, cfg)
        sd_height = float(scene.road_height_m if cfg.sd_road_height_m is None else cfg.sd_road_height_m)
    masking = None
    if cfg.masked_elements is not None and has_labels:
        from kitscenes_map_converter.masking import SceneMasking

        masking = SceneMasking(scene, conv, cfg)
    # max_frames, frame_step: a selection, not "left out"
    indices, reasons = _frame_indices(scene, cameras, cfg.max_frames, cfg.frame_step)
    frames: List[dict] = []
    t_gt = 0.0
    sentinel_points = 0
    for i in indices:
        frame = scene.frame(i)
        pose, T_world_base = frame.pose, np.asarray(frame.T_world_base, dtype=np.float64)
        offset = lift
        if cfg.ignore_map_elevation:
            # the flat map at z = 0, the base frame flat_base_height_m above it (SDTagNet's converter)
            pose, T_world_base = flat_pose(pose, T_world_base, cfg.flat_base_height_m)
            offset = np.array([0.0, 0.0, lift]) - T_world_base[:3, :3].T @ np.array([0.0, 0.0, cfg.flat_base_height_m])
            if cfg.dims == 2:
                offset = 0.0
        t0 = time.perf_counter()
        sentinels, masks = [], None
        try:
            lanes = None
            if not has_labels:
                gt, lanes = empty_gt(cfg)
            elif cfg.benchmark_labels:
                gt, lanes = benchmark_gt(spec, frame, cfg, converters)
            else:
                labels = conv(frame.pose)
                gt, sentinels = grouping_annotation(labels, cfg, offset)
                if masking is not None:
                    masks = masking.frame_masks(frame, labels, gt)
        except RuntimeError as err:  # the converter failed for this pose
            reasons[f"converter: {err}"] += 1
            continue
        sentinel_points += sum(d["points_dropped"] for d in sentinels)
        sd = None
        if sd_map is not None:
            from kitscenes_map_converter.sdprior import is_empty, sdtagnet_prior

            sd = sdtagnet_prior(sd_map, pose, cfg, sd_height, lift)
            sd_empty += is_empty(sd)
        t_gt += time.perf_counter() - t0
        try:
            ego = scene.ego(frame.t_ns)
            motion = {"velocity": np.asarray(ego.velocity, dtype=np.float64),
                      "angular_velocity": np.asarray(ego.angular_velocity, dtype=np.float64),
                      "acceleration": np.asarray(ego.acceleration, dtype=np.float64)}
        except Exception:  # PoseUnavailable at the ends of the poses
            motion = None
        frames.append({
            "index": int(i),
            "t_ns": int(frame.t_ns),
            "token": frame.token,
            "T_world_ego": (T_world_base @ T_base_ego if cfg.ignore_map_elevation else
                            np.asarray(frame.T_world_road if road else frame.T_world_base, dtype=np.float64)),
            "motion": motion,
            "gt": gt,
            "lanes": lanes,
            "sd": sd,
            "masks": masks,
            "sentinels": sentinels,
            # test infos keep every frame (no drop_empty without labels)
            "empty": has_labels and not any(len(gt[cls]) for cls in cfg.classes),
        })
    origin = scene.origin if has_labels else None
    return {
        "scene_id": scene.id,
        "split": scene.release_split,  # the release folder: the image references
        "output_split": output_split,
        "has_labels": has_labels,
        "ego_motion": ego_motion_source(scene),
        "city": None if info is None else info.city,
        "lidar": None if info is None else info.lidar,
        "map_changed": bool(split_info is not None and split_info.family == "map_change"),
        "origin": None if origin is None else {"lat": float(origin.lat), "lon": float(origin.lon)},
        "road_height_m": float(scene.road_height_m),
        "num_frames": int(scene.num_frames),
        "cameras": cams,
        "frames": frames,
        "skipped_frames": dict(reasons),
        "sd_snapshot": sd_snapshot,
        "sd_empty_frames": int(sd_empty),
        "sentinel_points_dropped": int(sentinel_points),
        "seconds": {"total": time.perf_counter() - t_start, "gt": t_gt},
    }
