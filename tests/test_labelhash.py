"""labels_id: a content hash of a split's labels, independent of the environment."""

import numpy as np

from kitscenes_map_converter import ExportConfig
from kitscenes_map_converter.labelhash import scene_digest, split_labels_id
from kitscenes_map_converter.records import empty_gt

CAMS = ("camera_ring_front",)


def _record(scene_id="s-1", n=5, shift=0.0, empty=()):
    frames = []
    for i in range(n):
        line = np.stack([np.linspace(-10, 10, 20) + shift, np.full(20, 2.0), np.zeros(20)], 1).astype(np.float32)
        frames.append({"index": i, "t_ns": i * 100_000_000, "token": f"{scene_id}_{i:04d}", "empty": i in empty,
                       "T_world_ego": np.eye(4) * (i + 1), "motion": None,
                       "gt": {"divider": [] if i in empty else [{"points": line, "ids": (7, 8), "piece": 0}],
                              "ped_crossing": [], "boundary": []}})
    return {"scene_id": scene_id, "frames": frames, "has_labels": True,
            "cameras": {c: {"K": np.eye(3)} for c in CAMS}}


def _id(recs, cfg=ExportConfig(cameras=CAMS), has_labels=True):
    return split_labels_id(cfg, [scene_digest(r, cfg) for r in recs], has_labels)


def test_same_labels_same_id():
    a = _id([_record("a"), _record("b")])
    assert len(a) == 16 and a == _id([_record("a"), _record("b")])
    other = _record("a")
    for fr in other["frames"]:
        fr["T_world_ego"] = fr["T_world_ego"] * 2  # poses and cameras are not labels
    other["cameras"]["camera_ring_front"]["K"] = np.eye(3) * 3
    assert _id([other, _record("b")]) == a


def test_label_changes_give_a_new_id():
    a = _id([_record("a")])
    assert _id([_record("a", shift=1e-3)]) != a  # 1 mm
    assert _id([_record("a", shift=2e-6)]) == a  # float noise of another environment: rounded to 0.1 mm
    assert _id([_record("a", empty=(2,))]) != a  # a frame dropped
    assert _id([_record("a")], ExportConfig(cameras=CAMS, drop_empty=False)) != a  # semantics
    assert _id([_record("a")], ExportConfig(cameras=CAMS, roi=(-20, -10, 20, 10))) != a
    keyed = _record("a")
    keyed["frames"][0]["gt"]["divider"][0]["ids"] = (7, 9)
    assert _id([keyed]) != a
    assert _id([_record("a"), _record("b")]) != _id([_record("b"), _record("a")])  # file order


def test_test_infos_hash_tokens_and_semantics():
    cfg = ExportConfig(cameras=CAMS)
    rec = _record("t")
    rec["has_labels"] = False
    for fr in rec["frames"]:
        fr["gt"], _ = empty_gt(cfg)
        fr["empty"] = False
    a = _id([rec], has_labels=False)
    fewer = dict(rec, frames=rec["frames"][:-1])
    assert _id([fewer], has_labels=False) != a and _id([rec], has_labels=True) != a


def test_converter_grouping_annotation_is_hashed():
    cfg = ExportConfig.profile("mapqr", cameras=CAMS)
    rec = _record("a")
    for fr in rec["frames"]:
        gt, _ = empty_gt(cfg)
        gt["road_border"] = [np.zeros((20, 3))]
        gt["road_border_map_data_idx"] = [3]
        fr["gt"] = gt
    a = _id([rec], cfg)
    rec["frames"][1]["gt"]["te_to_te_edges"] = [("te_tl_car", 0, "te_stop_line", 0)]
    assert _id([rec], cfg) != a
