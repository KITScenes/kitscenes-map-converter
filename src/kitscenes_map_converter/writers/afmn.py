"""AFMN's layout (``ExportConfig.layout="afmn"``, profile ``afmn``): the files of AFMN's
``tools/data_converter/kitscenes_converter.py`` (the converter of its paper runs).

- ``afmn/<prefix>_map_infos_<split><infos_suffix>.pkl``: ``{"samples": [...], "id2map": {scene_id: {label_set:
  "labels/<label_set>/<scene_id>.pkl"}}, "metadata": {...}}``, one sample per frame (10 Hz, without the frames
  with no element of the grouping with ``drop_empty``; AFMN subsamples with ``interval``) with
  ``token``, ``scene_id``, ``frame_idx``, ``scene_name``, ``sample_idx``, ``prev`` / ``next`` (tokens, -1 at the
  scene ends), ``e2g_translation``, ``e2g_rotation``, ``cams{camera: {intrinsics, extrinsics}}`` (+ the converter's
  ``split``, ``log_id``, ``t_ns``, ``timestamp``, ``location``, ``map_changed``). A second run with another
  grouping into the same folder adds its label set to ``id2map`` (AFMN converts ``maptr_simple`` and ``default``
  into one file; both must keep the same frames, else the run stops). ``metadata``: the label provenance of the
  other formats (``label_recipe``, ``labels_id``, ``labels_provenance``, ``num_samples``, ``has_labels``, ...) and
  ``label_sets`` (label set -> its ``labels_id``); the label set's ``manifest.json`` has ``labels_id`` and
  ``labels_provenance``, ``label_recipe`` and ``use_imu`` per split; AFMN's dataset reads only ``samples`` and ``id2map``. Test splits (no maps):
  every frame, label caches with empty frames, ``has_labels`` False.
- ``afmn/labels/<label_set>/<scene_id>.pkl``: ``{"scene_id", "grouping", "extent", "n_points_lanes",
  "n_points_te", "frames": {frame_idx: {class: [(N, D) float64], "_instance_ids": {class: [index]},
  "_te_edges": [(src_class, src_index, tgt_class, tgt_index)], "_sentinel_dropped": [...]}}}`` (3D also
  ``coord_dim``, ``coordinate_frame`` = "ego", ``geometry_version``, ``z_range``), and ``manifest.json``. Label set
  ``<grouping>_<L>x<W>`` (+ ``_3d_v1`` in 3D) of the ROI's size. Only classes with elements are keys of a frame.

Classes (AFMN's taxonomy v3): grouping ``maptr_simple``: ``divider`` (the converter's ``Divider``: every lane and
bike-lane marking), ``boundary`` (``RoadBorder`` of that grouping, which chains road borders, curbstones and fences)
and ``ped_crossing`` (``PedestrianCrossing``, zebra crossings included); nothing else, no edges. Other groupings:
the annotation keys (``road_border``, ``dashed``, ..., ``te_stop_line``, ...) without ``virtual``, ``unknown``,
``te_unknown``, ``te_ts_misc`` (54 classes; v2 also left out ``te_ts_crossbuck``); ``_instance_ids`` / edge indices are the element's index among
the API's labels of its type (``<key>_map_data_idx``), edges only between kept elements.
"""

from __future__ import annotations

import datetime
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from kitscenes_map_converter import pickling
from kitscenes_map_converter.config import ExportConfig

#: AFMN's class names of the ``maptr_simple`` label set, by annotation key.
MAPTR_SIMPLE_CLASSES = {"divider": "divider", "road_border": "boundary", "pedestrian_crossing": "ped_crossing"}
#: Annotation keys AFMN's 54-class taxonomy leaves out (its EXCLUDED_RAW_CLASSES: Virtual, Unknown, TSMisc).
EXCLUDED_KEYS = frozenset({"virtual", "unknown", "te_unknown", "te_ts_misc"})
#: The taxonomy version of AFMN these class names follow (v3: ``te_ts_crossbuck`` added).
TAXONOMY_VERSION = "v3"
GEOMETRY_VERSION = "3d_v1"
Z_TOLERANCE = 1e-6


def label_set_name(cfg: ExportConfig) -> str:
    length, width = cfg.roi_size
    base = f"{cfg.grouping}_{int(length)}x{int(width)}"
    return base if cfg.dims == 2 else f"{base}_{GEOMETRY_VERSION}"


def infos_path(out_dir: str, cfg: ExportConfig, split: str) -> str:
    return os.path.join(out_dir, "afmn", f"{cfg.prefix}_map_infos_{split}{cfg.infos_suffix}.pkl")


def label_settings(cfg: ExportConfig) -> dict:
    """What the labels of a label set depend on beyond its name (grouping and extent): recorded in its
    ``manifest.json`` (``converter_settings``) and compared before a run writes into it."""
    return {"frame": cfg.frame, "roi": list(cfg.roi), "dims": cfg.dims, "crosswalks": cfg.crosswalks,
            "sampling": cfg.sampling, "te_sampling": cfg.te_sampling, "min_element_length": cfg.min_element_length,
            "chaining": cfg.chaining, "max_height_diff": cfg.max_height_diff,
            "ignore_map_elevation": cfg.ignore_map_elevation,
            "flat_base_height_m": cfg.flat_base_height_m if cfg.ignore_map_elevation else None,
            "z_range": list(cfg.z_range) if cfg.dims == 3 else None}


def label_set_conflicts(out_dir: str, cfg: ExportConfig) -> List[str]:
    """How the label set this run writes, if it already exists, was made with other settings (empty: none, or
    no label set yet): point counts, height filter, coordinate dims, z range, geometry version, taxonomy version and
    every setting of :func:`label_settings`. A manifest without ``converter_settings`` conflicts in every setting."""
    path = os.path.join(out_dir, "afmn", "labels", label_set_name(cfg), "manifest.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh)
    want = {"n_points_lanes": _n_points(cfg.sampling), "n_points_te": _n_points(cfg.te_sampling or cfg.sampling),
            "max_height_diff": cfg.max_height_diff, "coord_dim": cfg.dims}
    have = {k: old.get(k) for k in want}
    if cfg.dims == 3:
        want.update(geometry_version=GEOMETRY_VERSION, z_range=list(cfg.z_range))
        have.update(geometry_version=old.get("geometry_version"), z_range=old.get("z_range"))
    if cfg.grouping != "maptr_simple":  # the 3 classes of maptr_simple are the same in every taxonomy version
        want["taxonomy_version"], have["taxonomy_version"] = TAXONOMY_VERSION, old.get("taxonomy_version")
    settings = old.get("converter_settings") or {}
    want.update({f"converter_settings.{k}": v for k, v in label_settings(cfg).items()})
    have.update({f"converter_settings.{k}": settings.get(k) for k in label_settings(cfg)})
    return [f"{k}: {have[k]!r} there, {want[k]!r} in this run" for k in want if have[k] != want[k]]


def reset_label_set(out_dir: str, cfg: ExportConfig) -> List[str]:
    """Remove the label set this run writes (its ``manifest.json`` and the scene files it lists); returns the
    removed scene ids."""
    label_dir = os.path.join(out_dir, "afmn", "labels", label_set_name(cfg))
    path = os.path.join(label_dir, "manifest.json")
    with open(path, encoding="utf-8") as fh:
        scenes = sorted(json.load(fh).get("scenes", {}))
    for sid in scenes:
        f = os.path.join(label_dir, f"{sid}.pkl")
        if os.path.isfile(f):
            os.unlink(f)
    os.unlink(path)
    return scenes


def class_of(key: str, cfg: ExportConfig) -> Optional[str]:
    """AFMN's class of an annotation key (None: not in AFMN's label set)."""
    if cfg.grouping == "maptr_simple":
        return MAPTR_SIMPLE_CLASSES.get(key)
    return None if key in EXCLUDED_KEYS else key


def _n_points(name: str) -> Optional[int]:
    return int(name[len("fixed"):]) if name.startswith("fixed") else None


def frame_labels(gt: dict, sentinels: Sequence[dict], cfg: ExportConfig) -> dict:
    """One frame of a label cache from the converter-grouping annotation *gt* (see the module docs)."""
    out: Dict[str, list] = {}
    ids: Dict[str, list] = {}
    for key in cfg.classes:
        name = class_of(key, cfg)
        if name is None or not gt[key]:
            continue
        out.setdefault(name, []).extend(gt[key])
        ids.setdefault(name, []).extend(int(i) for i in gt[key + "_map_data_idx"])
    edges = []
    if cfg.grouping != "maptr_simple":
        def orig(key, pos):
            return int(gt[key + "_map_data_idx"][pos])

        for ka, pa, kb, pb in gt["te_to_te_edges"]:
            a, b = class_of(ka, cfg), class_of(kb, cfg)
            if a and b:
                edges.append((a, orig(ka, pa), b, orig(kb, pb)))
        for kt, pt, pc in gt["te_to_centerline_edges"]:
            t = class_of(kt, cfg)
            if t:
                edges.append((t, orig(kt, pt), "centerline", orig("centerline", pc)))
    drops = [{"class": class_of(d["key"], cfg) or d["key"], "element_id": d["element"],
              "points_dropped": d["points_dropped"], "points_kept": d["points_kept"]} for d in sentinels]
    out["_instance_ids"] = ids if cfg.grouping != "maptr_simple" else {}
    out["_te_edges"] = edges
    out["_sentinel_dropped"] = drops
    return out


def _sample(sc: dict, fr: dict, ordinal: int, cfg: ExportConfig) -> dict:
    from kitscenes_map_converter.writers.infos import scene_major_timestamp

    T = fr["T_world_ego"]
    cams = {cam: {"intrinsics": sc["cameras"][cam]["K"].copy(), "extrinsics": sc["cameras"][cam]["T_cam_ego"].copy(),
                  "width": sc["cameras"][cam]["width"], "height": sc["cameras"][cam]["height"]} for cam in cfg.cameras}
    return {
        "token": fr["token"], "scene_id": sc["scene_id"], "frame_idx": fr["index"], "scene_name": sc["scene_id"],
        "log_id": sc["scene_id"], "split": sc["split"], "t_ns": fr["t_ns"],
        "timestamp": scene_major_timestamp(ordinal, fr["t_ns"]), "location": sc["city"],
        "map_changed": sc["map_changed"], "e2g_translation": T[:3, 3].copy(), "e2g_rotation": T[:3, :3].copy(),
        "cams": cams,
    }


def _z_stats(frames: dict, z_range) -> dict:
    """AFMN's ``scene_geometry_stats`` of one scene (observed z, traffic lights / signs, out of z_range)."""
    zlo, zhi = z_range
    groups = {"all": [], "traffic_light": [], "traffic_sign": []}
    out_by_class: Dict[str, list] = {}
    for frame in frames.values():
        for name, lines in frame.items():
            if name.startswith("_"):
                continue
            for line in lines:
                z = np.asarray(line, dtype=np.float64)[:, 2]
                groups["all"].append(z)
                if name.startswith("te_tl_"):
                    groups["traffic_light"].append(z)
                elif name.startswith("te_ts_"):
                    groups["traffic_sign"].append(z)
                n_out = int(((z < zlo - Z_TOLERANCE) | (z > zhi + Z_TOLERANCE)).sum())
                if n_out:
                    rec = out_by_class.setdefault(name, [0, float(z.min()), float(z.max())])
                    rec[0] += n_out
                    rec[1], rec[2] = min(rec[1], float(z.min())), max(rec[2], float(z.max()))

    def observed(values):
        return [float(min(v.min() for v in values)), float(max(v.max() for v in values))] if values else None

    stats = {"observed_z_range": observed(groups["all"]),
             "traffic_light_z_range": observed(groups["traffic_light"]),
             "traffic_sign_z_range": observed(groups["traffic_sign"]),
             "z_out_of_range_count": int(sum(v[0] for v in out_by_class.values()))}
    if out_by_class:
        stats["z_out_of_range_by_class"] = {k: {"count": v[0], "z_range": [v[1], v[2]]}
                                            for k, v in sorted(out_by_class.items(), key=lambda kv: -kv[1][0])}
    return stats


def _merged(stats: dict, key: str):
    ranges = [s[key] for s in stats.values() if s.get(key) is not None]
    return [min(r[0] for r in ranges), max(r[1] for r in ranges)] if ranges else None


def write_split(out_dir: str, cfg: ExportConfig, split: str, recs: Sequence[dict], dataset: Optional[dict] = None) -> dict:
    """Write AFMN's infos and label caches of one split; returns the paths and ``num_samples``."""
    from kitscenes_map_converter.records import api_version, lanelet2_version
    from kitscenes_map_converter.writers.infos import FileScenes, info_frames, metadata

    label_set = label_set_name(cfg)
    label_dir = os.path.join(out_dir, "afmn", "labels", label_set)
    os.makedirs(label_dir, exist_ok=True)
    samples: List[dict] = []
    id2map: Dict[str, dict] = {}
    scene_frames, scene_stats = {}, {}
    seen = FileScenes()
    for ordinal, sc in enumerate(recs):
        seen.add(sc)
        frames = info_frames(sc, cfg, 1)
        for k, fr in enumerate(frames):
            s = _sample(sc, fr, ordinal, cfg)
            s["sample_idx"] = len(samples)
            s["prev"] = frames[k - 1]["token"] if k > 0 else -1
            s["next"] = frames[k + 1]["token"] if k + 1 < len(frames) else -1
            samples.append(s)
        labels = {fr["index"]: frame_labels(fr["gt"], fr.get("sentinels") or (), cfg) for fr in frames}
        payload = {"scene_id": sc["scene_id"], "grouping": cfg.grouping, "extent": list(cfg.roi_size),
                   "n_points_lanes": _n_points(cfg.sampling), "n_points_te": _n_points(cfg.te_sampling or cfg.sampling),
                   "frames": labels}
        if cfg.dims == 3:
            payload.update(coord_dim=3, coordinate_frame="ego", geometry_version=GEOMETRY_VERSION,
                           z_range=list(cfg.z_range))
            scene_stats[sc["scene_id"]] = _z_stats(labels, cfg.z_range)
        pickling.dump(payload, os.path.join(label_dir, f"{sc['scene_id']}.pkl"))
        id2map[sc["scene_id"]] = {label_set: f"labels/{label_set}/{sc['scene_id']}.pkl"}
        scene_frames[sc["scene_id"]] = len(labels)

    # manifest of the label set (updated across splits and runs, as AFMN's converter did)
    manifest_path = os.path.join(label_dir, "manifest.json")
    manifest = {"scenes": {}}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)

    manifest.update(grouping=cfg.grouping, extent=list(cfg.roi_size), n_points_lanes=_n_points(cfg.sampling),
                    n_points_te=_n_points(cfg.te_sampling or cfg.sampling), taxonomy_version=TAXONOMY_VERSION,
                    kitscenes_version=api_version(), lanelet2_version=lanelet2_version(),
                    max_height_diff=cfg.max_height_diff, producer="kitscenes-map-converter (layout afmn)",
                    converter_settings=label_settings(cfg),
                    created_at=datetime.datetime.now().isoformat(timespec="seconds"))
    manifest["scenes"].update(scene_frames)
    # the labels_id of each split written into this label set (a content hash of its labels, labelhash), and
    # the provenance digest of the run that wrote it
    manifest["labels_id"] = {**manifest.get("labels_id", {}), split: (dataset or {}).get("labels_id")}
    manifest["labels_provenance"] = {**manifest.get("labels_provenance", {}),
                                     split: (dataset or {}).get("labels_provenance")}
    manifest["label_recipe"] = {**manifest.get("label_recipe", {}), split: cfg.labels}
    manifest["use_imu"] = {**manifest.get("use_imu", {}), split: cfg.imu}
    if cfg.dims == 3:
        stats = {**manifest.get("scene_geometry_stats", {}), **scene_stats}
        manifest.update(coord_dim=3, coordinate_frame="ego", geometry_version=GEOMETRY_VERSION,
                        z_range=list(cfg.z_range), scene_geometry_stats=stats,
                        observed_z_range=_merged(stats, "observed_z_range"),
                        traffic_light_z_range=_merged(stats, "traffic_light_z_range"),
                        traffic_sign_z_range=_merged(stats, "traffic_sign_z_range"),
                        z_out_of_range_count=int(sum(s["z_out_of_range_count"] for s in stats.values())))
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    os.replace(tmp, manifest_path)

    # infos; a run with another grouping into the same folder adds its label set to id2map
    path = infos_path(out_dir, cfg, split)
    from kitscenes_map_converter.writers.infos import share_tokens

    meta = share_tokens(metadata(cfg, split, "kitscenes-map-converter/afmn", dataset, **seen.keys(cfg, len(samples))),
                        samples)
    for key in ("cameras", "lane_segments", "sd_prior"):
        meta.pop(key, None)
    label_sets = {label_set: meta.get("labels_id")}
    if os.path.isfile(path):
        old = pickling.load(path)
        old_sets = {}
        for sets in old.get("id2map", {}).values():
            old_sets.update({name: None for name in sets})
        old_sets.update((old.get("metadata") or {}).get("label_sets") or {})
        others = {name: lid for name, lid in old_sets.items() if name != label_set}
        if others:
            if [s["token"] for s in old.get("samples", [])] != [s["token"] for s in samples]:
                raise ValueError(
                    f"{path} holds other frames (label sets {', '.join(sorted(others))}) than the label set "
                    f"{label_set} of this run (drop_empty keeps the frames with an element of the grouping; other "
                    "scenes or options). Convert every grouping of the file with the same scenes and --keep-empty, "
                    "or into another folder")
            for sid, sets in old.get("id2map", {}).items():
                id2map.setdefault(sid, {})
                id2map[sid] = {**{k: v for k, v in sets.items() if k != label_set}, **id2map[sid]}
            label_sets = {**others, **label_sets}
    meta["label_sets"] = dict(sorted(label_sets.items()))
    pickling.dump({"samples": samples, "id2map": id2map, "metadata": meta}, path)
    return {"afmn_infos": path, "afmn_labels": label_dir, "num_samples": len(samples)}
