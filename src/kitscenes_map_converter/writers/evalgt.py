"""The kitscenes-map-eval ground truth (``kitscenes-map-eval/map-gt``, version 1).

``{"format", "version", "meta": {"classes", "roi", "ego_frame", ...}, "samples": {token: {class: [{"points", "key",
"track"}]}}, "scenes": {scene: [tokens in time order]}, "road_height_m": {scene: metres}}``: the same GT as the
info pickles (cropped to
``meta.roi``, crosswalks as closed rings, road frame), points rounded to 0.1 mm. ``key`` is the element key
(``"ll2:<member ids>:<piece>"``, unique per sample and class); ``track`` is the scene-wide ID-based track of
the element over the frames of this file (see :mod:`kitscenes_map_converter.tracks`), for temporal metrics.
``road_height_m`` is each scene's ``scene.road_height_m`` (the road frame is the base frame moved down by it):
kitscenes-map-eval converts predictions in the other ego frame with it.

The samples are exactly the split's scored frames, ``eval_tokens`` of the info files' metadata
(:mod:`kitscenes_map_converter.evalframes`: by default every frame whose index is divisible by 4, without the
empty ones with ``drop_empty``); the tracks are computed on those frames (the stream infos' track ids by default).
``meta`` records it (``eval_frames``, ``eval_tokens``, ``frames_id``, ``drop_empty``, ``num_samples``) with the label
provenance (``label_recipe``, ``use_imu``, ``ego_motion``, ``lanelet2``, ``kitscenes_api``, ``labels_id``: the
split's content hash, the same as in its info files; ``labels_provenance``).
``meta`` comes after the samples in the file (its counts are known only then).
"""

from __future__ import annotations

import json
import os
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

from kitscenes_map_converter.config import ExportConfig
from kitscenes_map_converter.records import element_key
from kitscenes_map_converter.tracks import scene_tracks

FORMAT_GT = "kitscenes-map-eval/map-gt"
FORMAT_VERSION = 1
DECIMALS = 4


def _meta(cfg: ExportConfig, split: str, dataset: Optional[dict], seen, num_samples: int) -> dict:
    from kitscenes_map_converter.writers.infos import metadata

    mode = "exact" if cfg.chaining == "scene" else "overlap"
    meta = metadata(cfg, split, FORMAT_GT, dataset, track_match=mode, **seen.keys(cfg, num_samples))
    for key in ("format", "format_version", "cameras", "lane_segments"):
        meta.pop(key)
    return meta


def _scene_samples(sc: dict, cfg: ExportConfig, scored=None) -> Iterator[Tuple[str, dict]]:
    """``(token, {class: [{"points", "key", "track"}]})`` of the scored frames of one scene, in time order
    (*scored*: the split's ``eval_tokens``; None: the scene's own share by the default rule)."""
    from kitscenes_map_converter.evalframes import eval_tokens, kept_frames

    if scored is None:
        scored = set(eval_tokens(cfg, [kept_frames(sc, cfg)]))
    frames = [fr for fr in sc["frames"] if fr["token"] in scored]
    if not frames:
        return
    ids_per_frame = scene_tracks(frames, cfg.classes, "exact" if cfg.chaining == "scene" else "overlap")
    for fr, ids in zip(frames, ids_per_frame):
        yield fr["token"], {
            cls: [{"points": np.round(el["points"].astype(np.float64), DECIMALS).tolist(),
                   "key": element_key(el["ids"], el["piece"]),
                   "track": int(t)}
                  for el, t in zip(fr["gt"][cls], ids[cls])]
            for cls in cfg.classes
        }


def _scored(dataset: Optional[dict]):
    tokens = (dataset or {}).get("eval_tokens")
    return None if tokens is None else set(tokens)


def eval_gt_document(scenes: Sequence[dict], cfg: ExportConfig, split: str, dataset: Optional[dict] = None) -> dict:
    """The whole document in memory (:func:`write_eval_gt` writes the same bytes scene by scene)."""
    from kitscenes_map_converter.writers.infos import FileScenes

    samples, order, heights = {}, {}, {}
    seen = FileScenes()
    scored = _scored(dataset)
    for sc in scenes:
        seen.add(sc)
        for token, sample in _scene_samples(sc, cfg, scored):
            samples[token] = sample
            order.setdefault(sc["scene_id"], []).append(token)
            heights[sc["scene_id"]] = sc["road_height_m"]
    return {"format": FORMAT_GT, "version": FORMAT_VERSION, "samples": samples, "scenes": order,
            "road_height_m": heights, "meta": _meta(cfg, split, dataset, seen, len(samples))}


def write_eval_gt(scenes: Sequence[dict], cfg: ExportConfig, split: str, path: str,
                  dataset: Optional[dict] = None) -> None:
    """Write :func:`eval_gt_document` to *path* as :func:`write_json` would, holding one sample at a time
    (the points as JSON lists are the bulk of the export's memory otherwise)."""
    from kitscenes_map_converter.writers.infos import FileScenes

    def dumps(obj):
        return json.dumps(obj, separators=(",", ":"))

    order, heights = {}, {}
    seen = FileScenes()
    n = 0
    scored = _scored(dataset)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(dumps({"format": FORMAT_GT, "version": FORMAT_VERSION})[:-1])
        fh.write(',"samples":{')
        for sc in scenes:
            seen.add(sc)
            for token, sample in _scene_samples(sc, cfg, scored):
                fh.write(("" if not n else ",") + dumps(token) + ":" + dumps(sample))
                n += 1
                order.setdefault(sc["scene_id"], []).append(token)
                heights[sc["scene_id"]] = sc["road_height_m"]
        fh.write('},"scenes":' + dumps(order) + ',"road_height_m":' + dumps(heights)
                 + ',"meta":' + dumps(_meta(cfg, split, dataset, seen, n)) + "}")
    os.replace(tmp, path)


def write_json(doc: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(tmp, path)
