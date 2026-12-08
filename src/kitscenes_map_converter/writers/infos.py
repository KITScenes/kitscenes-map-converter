"""Info pickles: MapTRv2 "AV2 offline" format and the StreamMapNet-style format, plus MapTracker's tracks.

Both are ``{"samples": [...], "metadata": {...}}`` with one dict per frame,
scenes contiguous and in time order. See the README (Output formats) for the
fields.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from kitscenes_map_converter.config import PAPER_RECIPE, STREAM_CAT2ID, ExportConfig
from kitscenes_map_converter.records import element_key
from kitscenes_map_converter.tracks import scene_tracks

#: ``timestamp`` = scene ordinal * this + microseconds since the scene start: sorts scene-major (MapTRv2 sorts all
#: samples by it), and stays exact as a float64 (< 2**53) for 10**5 scenes.
TIMESTAMP_SCENE_STRIDE = 10**10


def scene_major_timestamp(ordinal: int, t_ns: int) -> int:
    return int(ordinal) * TIMESTAMP_SCENE_STRIDE + int(t_ns) // 1000


def can_bus(T_world_ego: np.ndarray, motion) -> np.ndarray:
    """nuScenes-style CAN-bus vector (18,): position, quaternion (w, x, y, z), acceleration, angular velocity,
    velocity (ego axes, from ``scene.ego``; zeros where unknown), yaw in rad [0, 2 pi) and degrees."""
    from scipy.spatial.transform import Rotation

    out = np.zeros(18, dtype=np.float64)
    out[:3] = T_world_ego[:3, 3]
    x, y, z, w = Rotation.from_matrix(T_world_ego[:3, :3]).as_quat()
    out[3:7] = (w, x, y, z)
    if motion is not None:
        out[7:10] = motion["acceleration"]
        out[10:13] = motion["angular_velocity"]
        out[13:16] = motion["velocity"]
    yaw = float(np.arctan2(T_world_ego[1, 0], T_world_ego[0, 0])) % (2 * np.pi)
    out[16], out[17] = yaw, np.degrees(yaw)
    return out


def _sample(sc: dict, fr: dict, ordinal: int, cfg: ExportConfig, with_sd: bool = False) -> dict:
    T = fr["T_world_ego"]
    cams = {}
    for cam in cfg.cameras:
        c = sc["cameras"][cam]
        cams[cam] = {
            "width": c["width"],
            "height": c["height"],
            "intrinsics": c["K"].copy(),
            "extrinsics": c["T_cam_ego"].copy(),
            "e2g_translation": T[:3, 3].copy(),
            "e2g_rotation": T[:3, :3].copy(),
        }
    s = {
        "token": fr["token"],
        "split": sc["split"],
        "scene_id": sc["scene_id"],
        "frame_idx": fr["index"],
        "log_id": sc["scene_id"],
        "scene_name": sc["scene_id"],
        "scene_token": sc["scene_id"],
        "t_ns": fr["t_ns"],
        "timestamp": scene_major_timestamp(ordinal, fr["t_ns"]),
        "location": sc["city"],
        "map_changed": sc["map_changed"],
        "e2g_translation": T[:3, 3].copy(),
        "e2g_rotation": T[:3, :3].copy(),
        "ego2global": T.copy(),
        "cams": cams,
        "lidar_path": "",
        "can_bus": can_bus(T, fr["motion"]),
    }
    # the SD-map prior (ExportConfig.sd_prior), in the annotation as SDTagNet reads it (MapTRv2 infos only)
    sd = (fr.get("sd") or {}) if with_sd else {}
    if not cfg.benchmark_labels:
        s["annotation"] = {**fr["gt"], **sd} if sd else fr["gt"]
        return s
    s["annotation"] = {**{cls: [el["points"] for el in fr["gt"][cls]] for cls in cfg.classes}, **sd}
    s["annotation_keys"] = {cls: [element_key(el["ids"], el["piece"]) for el in fr["gt"][cls]] for cls in cfg.classes}
    if cfg.lane_segments:
        lanes = fr["lanes"]
        s["lane_segments"] = [el["points"] for el in lanes["segments"]]
        s["lane_segment_keys"] = [element_key(el["ids"], el["piece"]) for el in lanes["segments"]]
        s["lane_to_lane"] = lanes["lane_to_lane"]
    return s


#: Version of the info and GT layout (2: images by reference; 3: camera order of kitscenes.CAMERA_RING_NAMES,
#: ``frame`` and ``grouping`` options, no prose or image locators in the metadata).
FORMAT_VERSION = 3


class FileScenes:
    """What the label provenance of one file says about its scenes (``ego_motion``, ``has_labels``), collected
    while the writer goes through them."""

    def __init__(self) -> None:
        self.ego_motion = {"imu": 0, "poses": 0, "none": 0}
        self.has_labels = True
        self.n_scenes = 0

    def add(self, sc: dict) -> None:
        source = sc.get("ego_motion", "poses") or "none"
        self.ego_motion[source] = self.ego_motion.get(source, 0) + 1
        self.has_labels = self.has_labels and sc.get("has_labels", True)
        self.n_scenes += 1

    def keys(self, cfg: ExportConfig, num_samples: int) -> dict:
        """``ego_motion``, ``num_samples``, ``drop_empty`` (False without labels: every frame) and ``has_labels``."""
        return {"ego_motion": dict(self.ego_motion), "num_samples": int(num_samples),
                "drop_empty": bool(cfg.drop_empty and self.has_labels), "has_labels": bool(self.has_labels)}


def metadata(cfg: ExportConfig, split: str, fmt: str, dataset: Optional[dict] = None, **extra) -> dict:
    """The ``metadata`` of an info file (see the README); *dataset*: :func:`kitscenes_map_converter.records.dataset_info`
    and the label provenance (``export.provenance``); *extra*: the file's own keys (``FileScenes.keys``, ...)."""
    from kitscenes_map_converter import __version__
    from kitscenes_map_converter.records import api_version, lanelet2_version

    return {
        "format": fmt,
        "format_version": FORMAT_VERSION,
        "dataset": "KITScenes",
        **(dataset or {}),
        "split": split,
        "classes": list(cfg.classes),
        "grouping": cfg.grouping,
        "crosswalks": cfg.crosswalks,
        "roi": list(cfg.roi),
        "dims": cfg.dims,
        "lane_segments": cfg.lane_segments,
        "ego_frame": cfg.frame,
        "cameras": list(cfg.cameras),
        "chaining": cfg.chaining,
        "sampling": cfg.sampling,
        "max_height_diff": cfg.max_height_diff,
        "virtual": cfg.virtual,
        "ignore_map_elevation": cfg.ignore_map_elevation,
        "flat_base_height_m": cfg.flat_base_height_m if cfg.ignore_map_elevation else None,
        "masked_elements": None if cfg.masked_elements is None else list(cfg.masked_elements),
        "te_sampling": cfg.te_sampling,
        "min_element_length": cfg.min_element_length,
        "sd_prior": None if cfg.sd_prior is None else {
            "kind": cfg.sd_prior, "snapshot": cfg.sd_snapshot, "road_height_m": cfg.sd_road_height_m,
            "relevant_tags_only": cfg.sd_relevant_tags_only, "repair_encoding": cfg.repair_encoding,
            "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"},
        "frame_step": cfg.frame_step,
        # whether the labels are cut exactly to the roi (the default recipe) or as the lanelet2 converter cuts them
        # (paper-v2.0.0: elements can reach a few cm past the roi); kitscenes-map-eval clips neither side then
        "exact_cut": cfg.labels != PAPER_RECIPE,
        "versions": {"kitscenes-map-converter": __version__, "kitscenes": api_version(), "lanelet2": lanelet2_version()},
        **extra,
    }


def share_tokens(meta: dict, samples: Sequence[dict]) -> dict:
    """``meta["eval_tokens"]`` as the samples' own token strings (new strings where a token is not a sample), so
    that the pickle does not depend on which string objects the run happened to share (resumed runs write the
    same bytes)."""
    if meta.get("eval_tokens") is None:
        return meta
    own = {s["token"]: s["token"] for s in samples}
    meta["eval_tokens"] = [own[t] if t in own else t.encode().decode() for t in meta["eval_tokens"]]
    return meta


def stream_frames(sc: dict, cfg: ExportConfig, scored=None) -> List[dict]:
    """The frames of a scene in the stream infos: every ``stream_interval``-th frame index (:func:`info_frames`), or,
    with *scored* (the paper recipe's ``eval_tokens``), the kept frames among them."""
    if scored is None:
        return info_frames(sc, cfg, cfg.stream_interval)
    return [fr for fr in info_frames(sc, cfg, 1) if fr["token"] in scored]


def info_frames(sc: dict, cfg: ExportConfig, interval: int) -> List[dict]:
    """The frames of a scene in an info file: those whose frame index is divisible by *interval* (the stream
    infos' 2.5 Hz at 4; the same rule as the default scored frames, ``evalframes``), without empty GT with
    ``drop_empty`` (a scene without labels keeps every frame: its frames are never ``empty``)."""
    frames = sc["frames"] if interval == 1 else [fr for fr in sc["frames"] if fr["index"] % interval == 0]
    return [fr for fr in frames if not fr["empty"]] if cfg.drop_empty else frames


def maptrv2_infos(scenes: Sequence[dict], cfg: ExportConfig, split: str, dataset: Optional[dict] = None) -> dict:
    """MapTRv2's AV2-offline info dict (``tools/maptrv2/custom_av2_map_converter.py``), every frame (10 Hz)."""
    samples: List[dict] = []
    seen = FileScenes()
    for ordinal, sc in enumerate(scenes):
        seen.add(sc)
        frames = info_frames(sc, cfg, 1)
        for k, fr in enumerate(frames):
            # one sample per masking variant (ExportConfig.masked_elements; random_whole_dataset: several)
            for spec, mask in (fr.get("masks") or [(None, None)]):
                s = _sample(sc, fr, ordinal, cfg, with_sd=True)
                if mask is not None:
                    s["annotation"] = {**s["annotation"], **mask}
                    s["masked_elements"] = list(spec)
                s["sample_idx"] = len(samples)
                s["prev"] = frames[k - 1]["token"] if k > 0 else ""
                s["next"] = frames[k + 1]["token"] if k + 1 < len(frames) else ""
                samples.append(s)
    meta = share_tokens(metadata(cfg, split, "kitscenes-map-converter/maptrv2-av2", dataset, interval=1,
                                 **seen.keys(cfg, len(samples))), samples)
    return {"samples": samples, "metadata": meta}


def stream_infos_and_tracks(scenes: Sequence[dict], cfg: ExportConfig, split: str,
                            dataset: Optional[dict] = None) -> tuple:
    """StreamMapNet-style infos (also MapTracker, GlobalMapNet, HRDX) and MapTracker's ``_gt_tracks.pkl`` dict.

    The tracks file is ``{scene_name: {"sample_ids": [index into samples], "instance_ids": [{label: {local index:
    track id}} per sample]}}`` with MapTracker's labels (``STREAM_CAT2ID``); local index = position in
    ``sample["annotation"][class]``.

    Frames: those of :func:`stream_frames` (by default every ``stream_interval``-th frame index, the scored frames;
    the paper recipe: exactly its scored frames, every 4th sample of the info list, so within a scene still 4 frames
    apart, only the phase differs per scene).
    """
    mode = "exact" if cfg.chaining == "scene" else "overlap"
    scored = None
    if cfg.labels == PAPER_RECIPE and (dataset or {}).get("eval_tokens") is not None:
        scored = set(dataset["eval_tokens"])
    samples: List[dict] = []
    tracks: Dict[str, dict] = {}
    max_tracks = 0
    seen = FileScenes()
    for ordinal, sc in enumerate(scenes):
        seen.add(sc)
        frames = stream_frames(sc, cfg, scored)
        if not frames:
            continue
        ids_per_frame = scene_tracks(frames, cfg.classes, mode)
        sample_ids, instance_ids = [], []
        for k, (fr, ids) in enumerate(zip(frames, ids_per_frame)):
            s = _sample(sc, fr, ordinal, cfg)
            s["sample_idx"] = len(samples)
            s["prev"] = frames[k - 1]["token"] if k > 0 else -1
            s["next"] = frames[k + 1]["token"] if k + 1 < len(frames) else -1
            s["lidar_fpath"] = ""
            s["annotation_track_ids"] = {cls: list(ids[cls]) for cls in cfg.classes}
            sample_ids.append(len(samples))
            instance_ids.append({STREAM_CAT2ID[cls]: {i: int(t) for i, t in enumerate(ids[cls])} for cls in cfg.classes})
            samples.append(s)
            for cls in cfg.classes:
                if ids[cls]:
                    max_tracks = max(max_tracks, max(ids[cls]) + 1)
        tracks[sc["scene_id"]] = {"sample_ids": sample_ids, "instance_ids": instance_ids}
    meta = metadata(cfg, split, "kitscenes-map-converter/stream", dataset,
                    interval=cfg.stream_interval if scored is None else None,
                    stream_frames="scene_index_mod" if scored is None else "eval_tokens",
                    **seen.keys(cfg, len(samples)),
                    cat2id={c: STREAM_CAT2ID[c] for c in cfg.classes},
                    tracks={"protocol": "id", "match": mode, "max_tracks_per_scene_and_class": max_tracks})
    share_tokens(meta, samples)
    return {"samples": samples, "metadata": meta}, tracks
