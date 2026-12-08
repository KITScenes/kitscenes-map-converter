"""The info writers on a synthetic scene record (no dataset needed): image references, locators, metadata."""

import pickle

import numpy as np
import pytest

from kitscenes_map_converter import ExportConfig, pickling
from kitscenes_map_converter.config import SCORED_INTERVAL
from kitscenes_map_converter.writers.evalgt import eval_gt_document
from kitscenes_map_converter.writers.infos import FORMAT_VERSION, maptrv2_infos, stream_infos_and_tracks

CAMS = ("camera_ring_front", "camera_ring_rear")


def _record(n_frames=6, scene_id="s-1", empty=()):
    cams = {c: {"K": np.array([[2000.0, 0, 1751.5], [0, 2000.0, 1135.5], [0, 0, 1]]), "T_cam_ego": np.eye(4),
                "width": 3504, "height": 2272} for c in CAMS}
    frames = []
    for i in range(n_frames):
        T = np.eye(4)
        T[0, 3] = float(i)
        line = np.stack([np.linspace(-10, 10, 20), np.full(20, 2.0), np.zeros(20)], 1).astype(np.float32)
        divider = [] if i in empty else [{"points": line, "ids": (7, 8), "piece": 0}]
        frames.append({"index": i, "t_ns": i * 100_000_000, "token": f"{scene_id}_{i * 100_000_000}",
                       "T_world_ego": T, "motion": None, "empty": i in empty,
                       "gt": {"divider": divider, "ped_crossing": [], "boundary": []}})
    return {"scene_id": scene_id, "split": "map_change_train", "output_split": "train", "city": "Karlsruhe",
            "lidar": "hesai", "map_changed": True, "origin": {"lat": 49.0, "lon": 8.4}, "road_height_m": 2.055,
            "num_frames": n_frames, "cameras": cams, "frames": frames, "skipped_frames": {},
            "seconds": {"total": 1.0, "gt": 0.1}}


DATASET = {"split_definition": {"name": "v2.0.0_default_geosplit", "id": "d863fd7751539f2f"},
           "kitscenes_api": "0.2.0", "dataset_manifest": "data/sequence_archives.csv",
           "dataset_manifest_sha256": "ab" * 32}


def test_samples_reference_images_only():
    cfg = ExportConfig(cameras=CAMS)
    d = maptrv2_infos([_record()], cfg, "train", DATASET)
    for k, s in enumerate(d["samples"]):
        assert (s["split"], s["scene_id"], s["frame_idx"]) == ("map_change_train", "s-1", k)
        assert list(s["cams"]) == list(CAMS)
        for c in s["cams"].values():
            assert set(c) == {"width", "height", "intrinsics", "extrinsics", "e2g_translation", "e2g_rotation"}
            assert c["intrinsics"][0, 2] == 1751.5  # full resolution K
    data = pickling.dumps(d)
    assert b"/data/" not in data and b"img_fpath" not in data


def test_metadata():
    cfg = ExportConfig(cameras=CAMS)
    meta = maptrv2_infos([_record()], cfg, "train", DATASET)["metadata"]
    assert meta["format_version"] == FORMAT_VERSION == 3
    assert meta["split_definition"]["name"] == "v2.0.0_default_geosplit"
    assert meta["dataset_manifest_sha256"] == "ab" * 32
    assert (meta["ego_frame"], meta["grouping"], meta["crosswalks"]) == ("road", "maptr", "polygons")
    assert meta["cameras"] == list(CAMS)
    # data only: no prose strings
    assert all(not isinstance(v, str) or len(v) < 80 for v in meta.values())
    stream, _ = stream_infos_and_tracks([_record()], cfg, "train", DATASET)
    assert stream["metadata"]["ego_frame"] == "road"
    doc = eval_gt_document([_record()], cfg, "train", DATASET)
    assert "cameras" not in doc["meta"] and doc["meta"]["split_definition"]["id"] == "d863fd7751539f2f"


def test_drop_empty_links_kept_frames():
    rec = _record(n_frames=6, empty=(2, 3))
    d = maptrv2_infos([rec], ExportConfig(cameras=CAMS, drop_empty=True), "train", DATASET)
    assert [s["frame_idx"] for s in d["samples"]] == [0, 1, 4, 5]
    assert d["samples"][2]["prev"] == d["samples"][1]["token"]  # linked across the dropped frames
    assert len(maptrv2_infos([rec], ExportConfig(cameras=CAMS, drop_empty=False), "train", DATASET)["samples"]) == 6
    stream, tracks = stream_infos_and_tracks([rec], ExportConfig(cameras=CAMS, drop_empty=True, stream_interval=2),
                                             "train", DATASET)
    assert [s["frame_idx"] for s in stream["samples"]] == [0, 4]
    # the eval GT: the scored frames (index divisible by 5) among the kept frames of the infos
    doc = eval_gt_document([rec], ExportConfig(cameras=CAMS), "train", DATASET)
    assert list(doc["samples"]) == [s["token"] for s in d["samples"] if s["frame_idx"] % SCORED_INTERVAL == 0]
    assert doc["meta"]["drop_empty"] is True and doc["meta"]["num_samples"] == 2
    gone = _record(n_frames=6, empty=(0,))
    assert list(eval_gt_document([gone], ExportConfig(cameras=CAMS), "train", DATASET)["samples"]) == [
        f"s-1_{SCORED_INTERVAL * 100_000_000}"]
    keep = eval_gt_document([rec], ExportConfig(cameras=CAMS, drop_empty=False, eval_interval=1), "train", DATASET)
    assert len(keep["samples"]) == 6 and keep["meta"]["drop_empty"] is False


def test_provenance_keys():
    prov = {"label_recipe": "default", "use_imu": True, "lanelet2": "1.2.3+kitscenes3", "kitscenes_api": "0.2.0",
            "labels_id": "0123456789abcdef"}
    rec = _record()
    rec["ego_motion"] = "imu"
    other = _record(scene_id="s-2")
    other["ego_motion"] = "poses"
    cfg = ExportConfig(cameras=CAMS)
    files = [maptrv2_infos([rec, other], cfg, "train", {**DATASET, **prov})["metadata"],
             stream_infos_and_tracks([rec, other], cfg, "train", {**DATASET, **prov})[0]["metadata"],
             eval_gt_document([rec, other], cfg, "train", {**DATASET, **prov})["meta"]]
    for meta in files:
        assert {k: meta[k] for k in prov} == prov
        assert meta["ego_motion"] == {"imu": 1, "poses": 1, "none": 0}
        assert meta["has_labels"] is True and meta["drop_empty"] is True
    assert files[0]["num_samples"] == 12 and files[1]["num_samples"] == 4 and files[2]["num_samples"] == 4


def test_label_free_test_infos():
    from kitscenes_map_converter.records import empty_gt

    cfg = ExportConfig(cameras=CAMS)
    rec = _record()
    rec["has_labels"] = False
    for fr in rec["frames"]:
        fr["gt"], _ = empty_gt(cfg)
        fr["empty"] = False  # build_scene: never empty without labels
    d = maptrv2_infos([rec], cfg, "test", DATASET)
    assert len(d["samples"]) == 6 and d["metadata"]["has_labels"] is False and d["metadata"]["drop_empty"] is False
    assert all(s["annotation"] == {"divider": [], "ped_crossing": [], "boundary": []} for s in d["samples"])
    assert d["samples"][1]["prev"] == d["samples"][0]["token"]
    gt, _ = empty_gt(ExportConfig.profile("mapqr"))
    assert gt["te_to_te_edges"] == [] and gt["road_border"] == [] and gt["road_border_map_data_idx"] == []


def test_grouping_annotation_is_passed_through():
    cfg = ExportConfig(cameras=CAMS, grouping="default", crosswalks="lines")
    rec = _record()
    anno = {k: [] for k in cfg.classes}
    anno["te_to_te_edges"] = [("te_tl_car", 0, "te_stop_line", 0)]
    for fr in rec["frames"]:
        fr["gt"] = anno
    s = maptrv2_infos([rec], cfg, "train", DATASET)["samples"][0]
    assert s["annotation"] is anno and "annotation_keys" not in s


def test_streamed_eval_gt_is_the_document(tmp_path):
    from kitscenes_map_converter.writers.evalgt import write_eval_gt, write_json

    cfg = ExportConfig(cameras=CAMS, eval_interval=2)
    scenes = [_record(scene_id="a"), _record(n_frames=0, scene_id="b"), _record(n_frames=5, scene_id="c")]
    write_json(eval_gt_document(scenes, cfg, "train", DATASET), str(tmp_path / "doc.json"))
    write_eval_gt(scenes, cfg, "train", str(tmp_path / "streamed.json"), DATASET)
    assert (tmp_path / "doc.json").read_bytes() == (tmp_path / "streamed.json").read_bytes()
    doc = eval_gt_document(scenes, cfg, "train", DATASET)
    assert doc["road_height_m"] == {"a": 2.055, "c": 2.055} and set(doc["scenes"]) == {"a", "c"}  # b has no frames
    write_eval_gt([], cfg, "train", str(tmp_path / "empty.json"), DATASET)
    write_json(eval_gt_document([], cfg, "train", DATASET), str(tmp_path / "empty_doc.json"))
    assert (tmp_path / "empty.json").read_bytes() == (tmp_path / "empty_doc.json").read_bytes()


def test_one_constant_for_the_scored_interval():
    from kitscenes_map_converter.config import SCORED_INTERVAL

    cfg = ExportConfig()
    assert cfg.eval_interval == cfg.stream_interval == SCORED_INTERVAL == 4  # 2.5 Hz


@pytest.mark.parametrize("n", [4, 5])
def test_stream_frames_are_the_scored_frames(n):
    """With the scored interval n (4 or 5) the stream infos and the eval GT have the same
    frames and the same track ids."""
    from kitscenes_map_converter.evalframes import eval_rule, eval_tokens, kept_frames

    cfg = ExportConfig(cameras=CAMS, eval_interval=n, stream_interval=n)
    a, b = _record(n_frames=13, scene_id="a"), _record(n_frames=9, scene_id="b", empty=(n,))
    assert eval_rule(cfg) == {"rule": "scene_index_mod", "interval": n}
    tokens = eval_tokens(cfg, [kept_frames(a, cfg), kept_frames(b, cfg)])
    assert tokens == ([fr["token"] for fr in a["frames"] if fr["index"] % n == 0]
                      + [fr["token"] for fr in b["frames"] if fr["index"] % n == 0 and fr["index"] != n])
    stream, _ = stream_infos_and_tracks([a, b], cfg, "train", DATASET)
    assert [s["token"] for s in stream["samples"]] == tokens
    doc = eval_gt_document([a, b], cfg, "train", {**DATASET, "eval_tokens": tokens})
    assert list(doc["samples"]) == tokens
    for s in stream["samples"]:
        assert [g["track"] for g in doc["samples"][s["token"]]["divider"]] == s["annotation_track_ids"]["divider"]


def test_scored_frames_and_frames_id():
    from kitscenes_map_converter.evalframes import eval_rule, eval_tokens, frames_id, kept_frames

    cfg = ExportConfig(cameras=CAMS)
    a, b = _record(n_frames=12, scene_id="a"), _record(n_frames=7, scene_id="b", empty=(5,))
    cfg = ExportConfig(cameras=CAMS, eval_interval=5, stream_interval=5)
    assert eval_rule(cfg) == {"rule": "scene_index_mod", "interval": 5}
    tokens = eval_tokens(cfg, [kept_frames(a, cfg), kept_frames(b, cfg)])
    assert tokens == [a["frames"][i]["token"] for i in (0, 5, 10)] + [b["frames"][0]["token"]]
    # the stream infos' frames are the same rule: their track ids are the eval GT's
    stream, _ = stream_infos_and_tracks([a, b], cfg, "train", DATASET)
    assert [s["token"] for s in stream["samples"]] == tokens
    doc = eval_gt_document([a, b], cfg, "train", DATASET)
    for s in stream["samples"]:
        assert [g["track"] for g in doc["samples"][s["token"]]["divider"]] == s["annotation_track_ids"]["divider"]
    paper = ExportConfig(cameras=CAMS, labels="paper-v2.0.0")
    assert eval_rule(paper) == {"rule": "list_stride", "interval": 4}
    listed = [t for t, _ in kept_frames(a, paper) + kept_frames(b, paper)]
    assert eval_tokens(paper, [kept_frames(a, paper), kept_frames(b, paper)]) == listed[::4]
    fid = frames_id(cfg, tokens, True)
    assert len(fid) == 16 and fid == frames_id(cfg, list(tokens), True)
    assert fid != frames_id(cfg, tokens[:-1], True) and fid != frames_id(paper, tokens, True)
    with pytest.raises(ValueError, match="eval_interval"):
        ExportConfig(labels="paper-v2.0.0", eval_interval=1)


@pytest.mark.parametrize("recipe", ["default", "paper-v2.0.0"])
def test_stream_frames_follow_the_scored_frames(recipe):
    """The stream infos hold the scored frames under both recipes (paper: every 4th sample of the info list,
    a phase per scene), and their track ids are the eval GT's."""
    from kitscenes_map_converter.evalframes import eval_tokens, kept_frames

    cfg = ExportConfig(cameras=CAMS, labels=recipe)
    recs = [_record(n_frames=10, scene_id="a"), _record(n_frames=7, scene_id="b")]
    tokens = eval_tokens(cfg, [kept_frames(r, cfg) for r in recs])
    data = {**DATASET, "eval_tokens": tokens}
    stream, _ = stream_infos_and_tracks(recs, cfg, "val", data)
    assert set(tokens) <= {s["token"] for s in stream["samples"]}
    doc = eval_gt_document(recs, cfg, "val", data)
    assert list(doc["samples"]) == tokens
    for s in stream["samples"]:
        assert [g["track"] for g in doc["samples"][s["token"]]["divider"]] == s["annotation_track_ids"]["divider"]
    if recipe == "paper-v2.0.0":  # b starts at list position 10: its phase is 2 (frames 2, 6)
        assert [s["frame_idx"] for s in stream["samples"]] == [0, 4, 8, 2, 6]
        assert stream["metadata"]["exact_cut"] is False and stream["metadata"]["stream_frames"] == "eval_tokens"


def test_camera_records_use_the_release_calibration():
    """A copy with downscaled images (kitscenes transcode, download --images half): scene.rig is scaled to the
    stored images, the infos carry the release calibration (scene.files.rig_original) so they serve every copy."""
    from types import SimpleNamespace

    from kitscenes_map_converter.records import camera_records

    K = np.array([[2000.0, 0, 1751.5], [0, 2000.0, 1135.5], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = (0.1, 0.2, 0.3)
    release = SimpleNamespace(cameras={c: SimpleNamespace(K=K, T_sensor_base=T, image_size=(3504, 2272)) for c in CAMS})
    half = SimpleNamespace(cameras={c: SimpleNamespace(K=np.diag([0.5, 0.5, 1.0]) @ K, T_sensor_base=T,
                                                       image_size=(1752, 1136)) for c in CAMS})
    scene = SimpleNamespace(rig=half, files=SimpleNamespace(rig_original=release))
    T_base_ego = np.eye(4)
    T_base_ego[2, 3] = -2.0
    cams = camera_records(scene, CAMS, T_base_ego)
    for c in CAMS:
        assert (cams[c]["width"], cams[c]["height"]) == (3504, 2272)
        np.testing.assert_array_equal(cams[c]["K"], K)
        np.testing.assert_array_equal(cams[c]["T_cam_ego"], T @ T_base_ego)
