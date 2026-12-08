"""The scored frames of a split: ``eval_frames`` (the rule), ``eval_tokens`` (the ordered tokens) and ``frames_id``.

One common set of scored frames for every model:

- default: ``{"rule": "scene_index_mod", "interval": 4}`` (``config.SCORED_INTERVAL``): per scene the frames whose
  frame index is divisible by 4 (2.5 Hz at KITScenes' 10 Hz). The same frames as the stream infos
  (``stream_interval``, the same constant), so the eval GT's track ids are the stream infos' track ids.
- recipe ``paper-v2.0.0``: ``{"rule": "list_stride", "interval": 4}``: every 4th sample of the split's info list
  (MapTRv2 infos, every frame, in their order): the MapTR family's ``load_interval=4``, the paper's "every fourth
  frame of the val split".

With ``drop_empty`` only kept frames are candidates (the info list the rules run over). ``eval_tokens`` is in every
info file's metadata (test infos too), the eval GT holds exactly those tokens, and ``frames_id`` (16 hex of
SHA-256 over the ordered ``eval_tokens`` and the label semantics, without GT) lets a hidden test GT check that a
submission was made on its frames. The test infos score every frame by the rule (they have no labels, so
nothing is dropped as empty): a hidden test GT is converted with ``--keep-empty`` to have the same tokens and
``frames_id``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, List, Sequence, Tuple

from kitscenes_map_converter.config import PAPER_RECIPE, ExportConfig

RULES = ("scene_index_mod", "list_stride")


def eval_rule(cfg: ExportConfig) -> dict:
    """``eval_frames`` of *cfg*: the paper recipe's list stride 4, else every ``eval_interval``-th frame index."""
    if cfg.labels == PAPER_RECIPE:
        return {"rule": "list_stride", "interval": 4}
    return {"rule": "scene_index_mod", "interval": int(cfg.eval_interval)}


def kept_frames(sc: dict, cfg: ExportConfig) -> List[Tuple[str, int]]:
    """``[(token, frame index)]`` of a scene record's frames in the info list (without the empty ones with
    ``drop_empty``), in time order."""
    from kitscenes_map_converter.writers.infos import info_frames

    return [(fr["token"], int(fr["index"])) for fr in info_frames(sc, cfg, 1)]


def eval_tokens(cfg: ExportConfig, scenes: Iterable[Sequence[Tuple[str, int]]]) -> List[str]:
    """The ordered scored tokens of a split from each scene's :func:`kept_frames`, in file order."""
    rule = eval_rule(cfg)
    n = rule["interval"]
    out: List[str] = []
    if rule["rule"] == "scene_index_mod":
        for frames in scenes:
            out += [t for t, i in frames if i % n == 0]
        return out
    position = 0
    for frames in scenes:
        for t, _ in frames:
            if position % n == 0:
                out.append(t)
            position += 1
    return out


def frames_id(cfg: ExportConfig, tokens: Sequence[str], has_labels: bool = True) -> str:
    """16 hex of SHA-256 over the ordered *tokens* and the label semantics (no GT).

    Not in it: ``has_labels`` and ``drop_empty`` (the tokens are the frame selection), so the label-free test
    infos and a hidden test GT converted with ``--keep-empty`` (every frame scored, as the test infos) have the
    same ``frames_id``; *has_labels* is accepted for symmetry with ``labels_id`` and not used."""
    from kitscenes_map_converter.labelhash import semantics

    sem = {k: v for k, v in semantics(cfg, True).items() if k not in ("has_labels", "drop_empty")}
    h = hashlib.sha256(json.dumps({"semantics": sem, "eval_frames": eval_rule(cfg)}, sort_keys=True).encode())
    for t in tokens:
        h.update(t.encode() + b"\n")
    return h.hexdigest()[:16]


def metadata_keys(cfg: ExportConfig, tokens: Sequence[str], has_labels: bool) -> dict:
    """``eval_frames``, ``eval_tokens`` and ``frames_id`` of a split (every info file's metadata, the eval GT)."""
    return {"eval_frames": eval_rule(cfg), "eval_tokens": list(tokens),
            "frames_id": frames_id(cfg, tokens, has_labels)}
