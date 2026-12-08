"""``labels_id``: a content hash of the labels of one split, the same in every environment.

``labels_id`` = the first 16 hex characters of SHA-256 over

- the label semantics: ``classes``, ``roi``, ``ego_frame``, ``dims``, ``crosswalks``, ``grouping``, ``sampling``,
  ``te_sampling``, ``drop_empty``, ``stream_interval``, the scored-frame rule (``evalframes.eval_rule``) and
  whether the split has labels;
- per scene in file order, per frame of the MapTRv2 / AFMN infos (``info_frames``: every frame, without the
  empty ones with ``drop_empty``) its token and its GT as written: every element's class, points (float64,
  rounded to 0.1 mm, ``np.round(x, 4)``, -0 as 0: the precision of the eval GT) and ids (element key / ``_map_data_idx``), the traffic-element
  edges, lane segments and masks where present; for the MapTR classes also the track ids of the stream infos'
  frames (the eval GT's are a function of these labels and its frames).

Not hashed: camera matrices, poses, images, the SD prior and everything else that is not a label, and no
version, path or file time. Same labels in any environment give the same id; any change of a label, of the frame
set or of the semantics gives a new one.

Why 0.1 mm and not 1 µm: the same conversion in two environments (Python 3.9 / numpy 1.23 and Python 3.12 /
numpy 2.5, both lanelet2 1.2.3+kitscenes3) differs by float noise (up to 1.9e-6 m, one float32 ulp at 30 m;
1e-7 m in float64): on 2 val scenes 13 (benchmark) and 19 (mapqr) elements round differently at 1 µm, 2 at
10 µm, none at 0.1 mm. A coordinate within the noise of a rounding boundary can still flip at 0.1 mm (about
2 * noise / 0.1 mm of the noisy coordinates); then the ids differ although the labels agree to 2e-6 m. A split without labels (test infos) hashes its tokens and semantics.

Each scene's part is computed once (:func:`scene_digest`, kept in its summary) and the split's id from those in
order (:func:`split_labels_id`), so the id is known before the split's files are written: the info files and
the eval GT of one split carry the same ``labels_id``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

import numpy as np

from kitscenes_map_converter.config import ExportConfig

#: Points are hashed rounded to 10**-DECIMALS m (0.1 mm, the eval GT's precision).
DECIMALS = 4


def _feed(h, obj: Any) -> None:
    """Feed a canonical serialization of *obj* (dicts by sorted key, sequences in order, arrays rounded)."""
    if isinstance(obj, dict):
        h.update(b"{%d" % len(obj))
        for k in sorted(obj, key=str):
            h.update(b"k" + str(k).encode() + b":")
            _feed(h, obj[k])
        h.update(b"}")
    elif isinstance(obj, (list, tuple)):
        h.update(b"[%d" % len(obj))
        for v in obj:
            _feed(h, v)
        h.update(b"]")
    elif isinstance(obj, np.ndarray) or isinstance(obj, np.generic):
        a = np.asarray(obj)
        if a.dtype.kind == "f":
            a = np.round(a.astype(np.float64), DECIMALS) + 0.0
        elif a.dtype.kind in "iub":
            a = a.astype(np.int64)
        else:
            h.update(b"o" + repr(a.tolist()).encode())
            return
        h.update(b"a" + str(a.shape).encode() + a.dtype.str.encode())
        h.update(np.ascontiguousarray(a).tobytes())
    elif isinstance(obj, float):
        _feed(h, np.float64(obj))
    elif isinstance(obj, (bool, int, str)) or obj is None:
        h.update(b"v" + repr(obj).encode())
    else:
        raise TypeError(f"labels_id: cannot hash {type(obj).__name__}")


def _eval_rule(cfg: ExportConfig) -> dict:
    from kitscenes_map_converter.evalframes import eval_rule

    return eval_rule(cfg)


def semantics(cfg: ExportConfig, has_labels: bool) -> dict:
    return {"classes": list(cfg.classes), "roi": list(cfg.roi), "ego_frame": cfg.frame, "dims": cfg.dims,
            "crosswalks": cfg.crosswalks, "grouping": cfg.grouping, "sampling": cfg.sampling,
            "te_sampling": cfg.te_sampling, "drop_empty": bool(cfg.drop_empty and has_labels),
            "stream_interval": cfg.stream_interval, "eval_frames": _eval_rule(cfg),
            "has_labels": bool(has_labels)}


def scene_digest(rec: dict, cfg: ExportConfig) -> str:
    """The SHA-256 (hex) of one scene's labels (see the module docs); a scene record of ``records.build_scene``."""
    from kitscenes_map_converter.tracks import scene_tracks
    from kitscenes_map_converter.writers.infos import info_frames

    h = hashlib.sha256()
    _feed(h, rec["scene_id"])
    for fr in info_frames(rec, cfg, 1):
        _feed(h, fr["token"])
        _feed(h, fr["gt"])
        for extra in ("lanes", "masks"):
            if fr.get(extra) is not None:
                _feed(h, fr[extra])
    if cfg.benchmark_labels and rec.get("has_labels", True) and cfg.labels != "paper-v2.0.0":
        # (paper recipe: the stream frames are the list-stride scored frames, known per split only; their track
        # ids are a function of the hashed labels and those frames)
        mode = "exact" if cfg.chaining == "scene" else "overlap"
        for interval in (cfg.stream_interval,):
            frames = info_frames(rec, cfg, interval)
            ids = scene_tracks(frames, cfg.classes, mode) if frames else []
            _feed(h, [fr["token"] for fr in frames])
            _feed(h, [{cls: [int(t) for t in per[cls]] for cls in cfg.classes} for per in ids])
    return h.hexdigest()


def split_labels_id(cfg: ExportConfig, scene_digests: Iterable[str], has_labels: bool) -> str:
    """The ``labels_id`` of a split from its scenes' :func:`scene_digest` in file order."""
    h = hashlib.sha256(json.dumps(semantics(cfg, has_labels), sort_keys=True).encode())
    for d in scene_digests:
        h.update(d.encode())
    return h.hexdigest()[:16]
