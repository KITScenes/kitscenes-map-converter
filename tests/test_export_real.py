"""End to end on a real KITScenes copy (train and val scenes), both layouts. Skipped without data."""

import json
import os
import pickle
import subprocess
import warnings

import numpy as np
import pytest

from conftest import CITY_MAPS, ROOT_EXTRACTED, ROOT_ZIP
from kitscenes_map_converter import ExportConfig, export, geometry
from kitscenes_map_converter.config import SCORED_INTERVAL, STREAM_CAT2ID

ROOTS = [r for r in (ROOT_ZIP, ROOT_EXTRACTED) if r]
pytestmark = pytest.mark.skipif(not ROOTS, reason="no KITScenes test set (KITSCENES_TESTSET[_ZIP])")
CFG = ExportConfig(workers=2, include_overlap=True)


def _chaining():
    from kitscenes.map import _lanelet2

    return "scene" if _lanelet2.has_reusable_map_data() else "frame"


def _paper_build_or_skip():
    """paper-v2.0.0 needs the paper's lanelet2 build (1.2.3+kitscenes3), not the one kitscenes[map] pins."""
    from kitscenes.map import LANELET2_PAPER_BUILD, _lanelet2

    found = _lanelet2._installed_version()
    if found != LANELET2_PAPER_BUILD:
        pytest.skip(f"label recipe paper-v2.0.0 needs lanelet2 {LANELET2_PAPER_BUILD} exactly; {found} is installed")


@pytest.fixture(scope="module", params=ROOTS, ids=lambda r: "zip" if r == ROOT_ZIP else "extracted")
def exported(request, tmp_path_factory):
    root = request.param
    out = tmp_path_factory.mktemp("export")
    city_maps = CITY_MAPS if root == ROOTS[0] else None
    cfg = ExportConfig(workers=2, include_overlap=True, chaining=_chaining(), splits=("train", "val", "test"),
                       city_gt=bool(city_maps or os.path.isdir(os.path.join(root, "lanelet2_hd_maps"))))
    logs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(root, str(out), cfg, city_maps=city_maps, log=logs.append)
    return root, str(out), cfg, manifest, logs


def _load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _labelled(manifest):
    """The splits with map labels (not the label-free test infos)."""
    return [s for s in manifest["splits"] if s not in manifest["label_free_splits"]]


def test_manifest_and_skips(exported):
    root, out, cfg, manifest, logs = exported
    assert not manifest["failed_scenes"]
    assert manifest["label_free_splits"] == ["test"] and not manifest["skipped_splits"]
    assert set(manifest["splits"]) == {"train", "val", "overlap_train_val", "test"}
    assert any("map_change_train: excluded" in n for n in manifest["notes"])
    import kitscenes

    ds = kitscenes.open(root)
    for split, ids in manifest["splits"].items():
        assert ids and all(ds.scene(i).split == split for i in ids)


def test_out_dir_inside_root_refused(tmp_path):
    with pytest.raises(ValueError, match="inside the dataset root"):
        export(ROOTS[0], os.path.join(ROOTS[0], "export_here"), CFG)


def test_maptrv2_infos(exported):
    root, out, cfg, manifest, _ = exported
    import kitscenes

    ds = kitscenes.open(root)
    for split in manifest["splits"]:
        d = _load(manifest["files"][split]["maptrv2"])
        samples = d["samples"]
        assert d["metadata"]["ego_frame"] == "road" and d["metadata"]["classes"] == list(cfg.classes)
        assert len(samples) == manifest["stats"][split]["frames"] > 0
        # ordering: MapTRv2 sorts by timestamp; that must keep scenes contiguous and in time order
        ts = [s["timestamp"] for s in samples]
        assert ts == sorted(ts) and len(set(ts)) == len(ts)
        assert len({s["token"] for s in samples}) == len(samples)
        scenes = [s["scene_name"] for s in samples]
        assert scenes == sorted(scenes, key=scenes.index)  # contiguous
        for a, b in zip(samples[:-1], samples[1:]):
            if a["scene_name"] == b["scene_name"]:
                assert a["t_ns"] < b["t_ns"] and a["next"] == b["token"] and b["prev"] == a["token"]
        for s in samples[:: max(1, len(samples) // 7)]:
            assert s["token"] == f"{s['scene_name']}_{s['frame_idx']:04d}" and s["log_id"] == s["scene_name"]
            assert isinstance(s["timestamp"], int) and float(s["timestamp"]) == s["timestamp"]
            for k in ("e2g_translation", "e2g_rotation", "ego2global", "can_bus"):
                assert type(s[k]) is np.ndarray and s[k].dtype == np.float64
            assert s["e2g_rotation"].shape == (3, 3) and s["can_bus"].shape == (18,)
            np.testing.assert_allclose(s["e2g_rotation"] @ s["e2g_rotation"].T, np.eye(3), atol=1e-9)
            assert s["lidar_path"] == ""
            scene = ds.scene(s["scene_name"])
            frame = scene.frame(s["frame_idx"])
            assert frame.t_ns == s["t_ns"]
            # ego = road frame
            np.testing.assert_allclose(s["ego2global"], frame.T_world_road, atol=1e-9)
            np.testing.assert_allclose(s["ego2global"][:3, 3] - frame.T_world_base[:3, 3],
                                       -scene.road_height_m * frame.T_world_base[:3, 2], atol=1e-9)
            assert list(s["cams"]) == list(cfg.cameras) == list(kitscenes.CAMERA_RING_NAMES)
            assert s["token"] == frame.token
            for cam, c in s["cams"].items():
                rc = scene.rig.cameras[cam]
                assert (c["width"], c["height"]) == tuple(rc.image_size)
                assert c["intrinsics"].shape == (3, 3) and c["extrinsics"].shape == (4, 4)
                np.testing.assert_allclose(c["intrinsics"], rc.K)  # full resolution
                # ego -> camera: a road-frame point maps like the base-frame point road_height_m higher
                p_road = np.array([10.0, 2.0, 0.3, 1.0])
                p_base = p_road - [0, 0, scene.road_height_m, 0]
                np.testing.assert_allclose(c["extrinsics"] @ p_road, rc.T_sensor_base @ p_base, atol=1e-9)
            # images by reference only (no paths): split, scene id, frame index, camera
            assert not any(k.startswith("img_") for c in s["cams"].values() for k in c)
            assert s["split"] == scene.split and s["scene_id"] == scene.id
            ref = ds.scene(s["scene_id"]).frame(s["frame_idx"])
            assert ref.image_bytes("camera_ring_front") == frame.image_bytes("camera_ring_front")
            assert set(s["annotation"]) == set(cfg.classes) == set(s["annotation_keys"])


def test_no_absolute_paths_and_metadata(exported):
    root, out, cfg, manifest, _ = exported
    for split in manifest["splits"]:
        for key in ("maptrv2", "stream", "tracks", "eval"):
            if key == "eval" and split in manifest["label_free_splits"]:
                assert key not in manifest["files"][split]
                continue
            with open(manifest["files"][split][key], "rb") as fh:
                data = fh.read()
            assert root.encode() not in data and out.encode() not in data, (split, key)
        meta = _load(manifest["files"][split]["maptrv2"])["metadata"]
        assert meta["format_version"] == 3 and meta["ego_frame"] == "road"
        assert meta["split_definition"] == {"name": "v2.0.0_default_geosplit", "id": "d863fd7751539f2f"}
        has_manifest = os.path.isfile(os.path.join(root, "data", "sequence_archives.csv"))
        assert (meta["dataset_manifest_sha256"] is not None) == has_manifest
    assert manifest["dataset_root"] == os.path.abspath(root)


def test_gt_cropped_closed_and_keyed(exported):
    _, out, cfg, manifest, _ = exported
    zs = []
    for split in _labelled(manifest):
        for s in _load(manifest["files"][split]["maptrv2"])["samples"]:
            for cls in cfg.classes:
                lines, keys = s["annotation"][cls], s["annotation_keys"][cls]
                assert len(lines) == len(keys) == len(set(keys))
                for p in lines:
                    assert p.dtype == np.float32 and p.ndim == 2 and p.shape[1] == cfg.dims and len(p) >= 2
                    assert geometry.inside_box(p, cfg.roi, tol=1e-4)
                    if cfg.sampling == "fixed20":
                        assert len(p) == 20
                    if cls == "ped_crossing":
                        assert geometry.is_closed(p) and geometry.signed_area(p) > 0
                    zs.append(np.median(p[:, 2]))
    # road frame: the map lies around z = 0 (the base frame would put it at about -2 m)
    assert abs(float(np.median(zs))) < 0.3


def test_stream_infos_and_tracks(exported):
    _, out, cfg, manifest, _ = exported
    for split in _labelled(manifest):
        files = manifest["files"][split]
        d, tracks = _load(files["stream"]), _load(files["tracks"])
        assert files["tracks"] == files["stream"][:-4] + "_gt_tracks.pkl"  # where MapTracker looks
        samples = d["samples"]
        maptr = _load(files["maptrv2"])["samples"]
        by_scene = {}
        for s in maptr:
            by_scene.setdefault(s["scene_name"], []).append(s["token"])
        assert sum(len(v["sample_ids"]) for v in tracks.values()) == len(samples)
        for scene, v in tracks.items():
            expected = by_scene[scene][:: cfg.stream_interval]
            got = [samples[i]["token"] for i in v["sample_ids"]]
            assert got == expected
            assert v["sample_ids"] == list(range(v["sample_ids"][0], v["sample_ids"][0] + len(got)))
            assert samples[v["sample_ids"][0]]["prev"] == -1
            for k, (i, inst) in enumerate(zip(v["sample_ids"], v["instance_ids"])):
                s = samples[i]
                if k:
                    assert s["prev"] == samples[i - 1]["token"]
                for cls in cfg.classes:
                    m = inst[STREAM_CAT2ID[cls]]
                    assert sorted(m) == list(range(len(s["annotation"][cls])))
                    assert len(set(m.values())) == len(m)  # one track per element in a frame
                    assert [m[j] for j in range(len(m))] == s["annotation_track_ids"][cls]
            # same element key in consecutive frames -> same track (scene chaining: keys are stable)
            if cfg.chaining == "scene":
                same = total = 0
                for i, j in zip(v["sample_ids"][:-1], v["sample_ids"][1:]):
                    for cls in cfg.classes:
                        a = dict(zip(samples[i]["annotation_keys"][cls], samples[i]["annotation_track_ids"][cls]))
                        b = dict(zip(samples[j]["annotation_keys"][cls], samples[j]["annotation_track_ids"][cls]))
                        for key in set(a) & set(b):
                            total += 1
                            same += a[key] == b[key]
                assert total and same / total > 0.97


def test_eval_gt_round_trip(exported):
    kitscenes_map_eval = pytest.importorskip("kitscenes_map_eval")
    _, out, cfg, manifest, _ = exported
    for split in _labelled(manifest):
        with open(manifest["files"][split]["eval"]) as fh:
            doc = json.load(fh)
        assert doc["format"] == "kitscenes-map-eval/map-gt" and doc["version"] == 1
        assert doc["meta"]["classes"] == list(cfg.classes) and doc["meta"]["roi"] == list(cfg.roi)
        gt = kitscenes_map_eval.parse_ground_truth(doc)  # validates, incl. unique keys
        infos = _load(manifest["files"][split]["maptrv2"])
        scored = infos["metadata"]["eval_tokens"]
        assert infos["metadata"]["eval_frames"] == {"rule": "scene_index_mod", "interval": SCORED_INTERVAL}
        assert doc["meta"]["frames_id"] == infos["metadata"]["frames_id"] and doc["meta"]["eval_tokens"] == scored
        maptr = [s for s in infos["samples"] if s["token"] in set(scored)]
        assert [s["token"] for s in maptr] == scored == [s["token"] for s in infos["samples"] if s["frame_idx"] % SCORED_INTERVAL == 0]
        assert list(doc["samples"]) == scored
        assert [t for toks in doc["scenes"].values() for t in toks] == scored
        s = maptr[len(maptr) // 2]
        for cls in cfg.classes:
            got = doc["samples"][s["token"]][cls]
            assert [g["key"] for g in got] == s["annotation_keys"][cls]
            for g, p in zip(got, s["annotation"][cls]):
                np.testing.assert_allclose(g["points"], p, atol=1e-4)
        pred = {t: {c: [{"points": i.points, "score": 1.0} for i in v] for c, v in per.items()}
                for t, per in gt.samples.items()}
        result = kitscenes_map_eval.evaluate(doc, {"samples": pred})
        # AP = 1 (up to float32: the evaluator stores AP as MapTR does)
        assert result.mAP == pytest.approx(1.0, abs=1e-6)
        assert all(c.ap == pytest.approx(1.0, abs=1e-6) for c in result.classes if c.num_gt)
        # every scene has its road height; the same GT in the base frame (z - h) scores 1 when stated as such
        assert doc["meta"]["ego_frame"] == "road" and set(doc["road_height_m"]) == set(doc["scenes"])
        scene_of = {t: sc for sc, toks in doc["scenes"].items() for t in toks}
        base = {t: {c: [{"points": i.points - [0, 0, doc["road_height_m"][scene_of[t]]], "score": 1.0} for i in v]
                    for c, v in per.items()} for t, per in gt.samples.items()}
        result = kitscenes_map_eval.evaluate(doc, {"format": "kitscenes-map-eval/map-pred", "meta": {"ego_frame": "base"},
                                               "samples": base})
        assert result.mAP == pytest.approx(1.0, abs=1e-6)
        # a shifted copy is no longer perfect
        shifted = {t: {c: [{"points": i.points + [0.8, 0.0, 0.0], "score": 1.0} for i in v] for c, v in per.items()}
                   for t, per in gt.samples.items()}
        assert kitscenes_map_eval.evaluate(doc, {"samples": shifted}).mAP < 1.0
        # the stream infos as predictions (their annotation and track ids): mAP = C-mAP = 1 at the scored frames
        stream = _load(manifest["files"][split]["stream"])
        assert [x["token"] for x in stream["samples"]] == scored
        assert stream["metadata"]["frames_id"] == doc["meta"]["frames_id"]
        pred = {"format": "kitscenes-map-eval/map-pred", "version": 1,
                "meta": {k: stream["metadata"][k] for k in ("labels_id", "label_recipe", "frames_id", "has_labels")},
                "samples": {x["token"]: {c: [{"points": p, "score": 1.0, "track": t} for p, t in
                                             zip(x["annotation"][c], x["annotation_track_ids"][c])]
                                         for c in cfg.classes} for x in stream["samples"]}}
        res, cres = kitscenes_map_eval.evaluate_consistency(doc, pred)
        assert res.mAP == pytest.approx(1.0, abs=1e-6) and cres.mAP == pytest.approx(1.0, abs=1e-6)
        for x in stream["samples"]:
            for c in cfg.classes:
                assert [g["track"] for g in doc["samples"][x["token"]][c]] == x["annotation_track_ids"][c]


def test_label_free_test_infos(exported):
    """The test split: every frame with cameras and poses, empty GT, has_labels False, no eval GT."""
    import kitscenes

    root, out, cfg, manifest, _ = exported
    files = manifest["files"]["test"]
    assert set(files) == {"maptrv2", "stream", "tracks"}
    ds = kitscenes.open(root)
    d = _load(files["maptrv2"])
    meta = d["metadata"]
    assert meta["has_labels"] is False and meta["drop_empty"] is False and meta["num_samples"] == len(d["samples"])
    # every frame scored by the 2 Hz rule; the stream infos have the same frames and frames_id
    assert meta["eval_tokens"] == [s["token"] for s in d["samples"] if s["frame_idx"] % SCORED_INTERVAL == 0]
    assert meta["eval_frames"] == {"rule": "scene_index_mod", "interval": SCORED_INTERVAL}
    n = sum(len(ds.scene(sid).frame_indices("camera_ring_front")) for sid in manifest["splits"]["test"])
    assert len(d["samples"]) == n
    for s in d["samples"][::23]:
        assert all(v == [] for v in s["annotation"].values()) and all(v == [] for v in s["annotation_keys"].values())
        frame = ds.scene(s["scene_id"]).frame(s["frame_idx"])
        assert s["token"] == frame.token and s["split"] == "test"
        np.testing.assert_allclose(s["ego2global"], frame.T_world_road, atol=1e-9)
    stream = _load(files["stream"])
    assert stream["metadata"]["has_labels"] is False and stream["samples"][0]["prev"] == -1
    assert stream["metadata"]["frames_id"] == meta["frames_id"]
    assert [s["token"] for s in stream["samples"]] == meta["eval_tokens"]


def test_provenance_in_every_file(exported):
    root, out, cfg, manifest, _ = exported
    ids = set()
    for split, files in manifest["files"].items():
        for key, path in files.items():
            if path.endswith(".pkl") and key != "tracks":
                meta = _load(path)["metadata"]
            elif path.endswith(".json"):
                with open(path) as fh:
                    meta = json.load(fh)["meta"]
            else:
                continue
            for k in ("label_recipe", "use_imu", "ego_motion", "lanelet2", "kitscenes_api", "num_samples",
                      "drop_empty", "has_labels", "labels_id", "labels_provenance", "eval_frames", "eval_tokens",
                      "frames_id"):
                assert k in meta, (split, key, k)
            assert meta["label_recipe"] == "default" and meta["use_imu"] is True
            assert sum(meta["ego_motion"].values()) == len(manifest["splits"][split])
            assert meta["labels_id"] == manifest["labels_id"][split]  # the infos and the eval GT of a split
            assert meta["frames_id"] == manifest["frames_id"][split]
            ids.add(meta["labels_provenance"])
    assert ids == {manifest["labels_provenance"]}
    assert len(set(manifest["labels_id"].values())) == len(manifest["splits"])  # one content hash per split
    for path in manifest["city_gt"].values():
        with open(path) as fh:
            assert json.load(fh)["meta_info"]["labels_provenance"] == manifest["labels_provenance"]


NUMPY1 = os.environ.get("KITSCENES_MAP_CONVERTER_NUMPY1_PYTHON")


@pytest.mark.skipif(not NUMPY1, reason="set KITSCENES_MAP_CONVERTER_NUMPY1_PYTHON to a python with numpy 1.x")
def test_pickles_load_under_numpy1(exported):
    _, out, cfg, manifest, _ = exported
    paths = [p for f in manifest["files"].values() for k, p in f.items() if p.endswith(".pkl")]
    code = ("import pickle, sys, numpy; assert numpy.__version__.startswith('1.')\n"
            "for p in sys.argv[1:]:\n"
            "    d = pickle.load(open(p, 'rb'))\n"
            "    if 'samples' in d:\n"
            "        s = d['samples'][0]; assert type(s['e2g_rotation']) is numpy.ndarray\n"
            "        assert s['annotation']['divider'] is not None\n"
            "print('ok', numpy.__version__)\n")
    res = subprocess.run([NUMPY1, "-I", "-c", code, *paths], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.startswith("ok 1.")


def test_city_gt(exported):
    root, out, cfg, manifest, _ = exported
    if not manifest["city_gt"]:
        pytest.skip("no city maps (KITSCENES_CITY_MAPS or <root>/lanelet2_hd_maps)")
    for city, path in manifest["city_gt"].items():
        with open(path) as fh:
            doc = json.load(fh)
        assert set(doc) == {"meta_info", "poses", "map_elements"}
        assert doc["meta_info"]["location"] == city and doc["poses"] == []
        cats = {e["category"] for e in doc["map_elements"]}
        assert cats <= {"road", "lane", "ped"} and {"road", "lane"} <= cats
        gids = [e["details"]["global_id"] for e in doc["map_elements"]]
        assert len(set(gids)) == len(gids) and all(len(g) == 16 for g in gids)
        for e in doc["map_elements"]:
            pts = np.array(e["coords"])
            assert pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 2
            if e["category"] == "ped":
                assert np.array_equal(pts[0], pts[-1])
        # a member line string is in one element only
        for cat in ("road", "lane"):
            members = [m for e in doc["map_elements"] if e["category"] == cat for m in e["details"]["map_ids"]]
            assert len(members) == len(set(members))
        # the served scenes' poses are inside the GT's extent (not those of the label-free test splits: the test
        # regions are cut out of the city maps)
        xy = np.concatenate([np.array(e["coords"]) for e in doc["map_elements"]])
        infos = [_load(manifest["files"][split]["maptrv2"]) for split in manifest["splits"]]
        maptr = [s for d in infos if d["metadata"]["has_labels"] for s in d["samples"]
                 if s["location"] == city and not s["map_changed"]]
        t = np.array([s["e2g_translation"][:2] for s in maptr])
        assert (t.min(0) > xy.min(0)).all() and (t.max(0) < xy.max(0)).all()


@pytest.fixture(scope="module")
def exported_mapqr(tmp_path_factory):
    out = tmp_path_factory.mktemp("mapqr")
    cfg = ExportConfig.profile("mapqr", workers=2, splits=("val",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOTS[0], str(out), cfg, log=lambda s: None)
    return ROOTS[0], cfg, manifest


def test_mapqr_profile(exported_mapqr):
    """MapQR's conventions: base frame, converter grouping with traffic elements and edges, MapTRv2 infos only."""
    import kitscenes

    root, cfg, manifest = exported_mapqr
    assert not manifest["failed_scenes"] and not manifest["city_gt"]
    files = manifest["files"]["val"]
    assert set(files) == {"maptrv2"} and files["maptrv2"].endswith("maptrv2/ll2_custom_map_infos_val.pkl")
    d = _load(files["maptrv2"])
    assert d["metadata"]["ego_frame"] == "base" and d["metadata"]["grouping"] == "default"
    ds = kitscenes.open(root)
    edges = 0
    for s in d["samples"][::37]:
        scene = ds.scene(s["scene_id"])
        frame = scene.frame(s["frame_idx"])
        assert s["token"] == frame.token and list(s["cams"]) == list(kitscenes.CAMERA_RING_NAMES)
        np.testing.assert_allclose(s["ego2global"], frame.T_world_base, atol=1e-12)
        for cam, c in s["cams"].items():
            np.testing.assert_allclose(c["extrinsics"], scene.rig.cameras[cam].T_sensor_base, atol=1e-12)
        a = s["annotation"]
        assert set(cfg.classes) <= set(a) and any(a[k] for k in cfg.classes)
        for k in cfg.classes:
            assert len(a[k]) == len(a[k + "_map_data_idx"])
            assert all(p.dtype == np.float64 and p.shape == (20, 3) for p in a[k])
        for ka, i, kb, j in a["te_to_te_edges"]:
            assert i < len(a[ka]) and j < len(a[kb])
        for kt, i, j in a["te_to_centerline_edges"]:
            assert i < len(a[kt]) and j < len(a["centerline"])
        edges += len(a["te_to_centerline_edges"])
        # base frame: the road is about 2 m below the origin
        zs = np.concatenate([p[:, 2] for p in a["road_border"] + a["dashed"]] or [np.zeros(1)])
        assert -2.6 < float(np.median(zs)) < -1.5
    assert edges


def test_lane_segments(tmp_path):
    """--lane-segments: lane centerlines cut to the box, their keys and successor edges indexing them."""
    cfg = ExportConfig(workers=1, splits=("val",), lane_segments=True, city_gt=False, chaining=_chaining())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOTS[0], str(tmp_path), cfg, log=lambda s: None)
    d = _load(manifest["files"]["val"]["maptrv2"])
    assert d["metadata"]["lane_segments"]
    edges = 0
    for s in d["samples"]:
        segs, keys, l2l = s["lane_segments"], s["lane_segment_keys"], s["lane_to_lane"]
        assert len(segs) == len(keys) == len(set(keys)) and l2l.dtype == np.int64 and l2l.shape[1:] == (2,)
        assert all(p.dtype == np.float32 and p.shape == (20, 3) and geometry.inside_box(p, cfg.roi, 1e-4) for p in segs)
        assert ((l2l >= 0) & (l2l < len(segs))).all()
        edges += len(l2l)
    assert edges
    stream = _load(manifest["files"]["val"]["stream"])["samples"]
    assert "lane_to_lane" in stream[0]


def test_hidden_test_gt_scores_a_test_submission(tmp_path):
    """A hidden test GT (a split with maps converted like the test infos: --keep-empty, so every frame of the
    2 Hz rule is scored) accepts a submission made from label-free infos of the same frames: frames_id equal,
    labels_id not compared (has_labels false), predictions for the other (10 Hz) frames ignored."""
    kitscenes_map_eval = pytest.importorskip("kitscenes_map_eval")
    from kitscenes_map_converter.evalframes import frames_id

    cfg = ExportConfig(workers=2, splits=("val",), drop_empty=False, city_gt=False, chaining=_chaining())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOTS[0], str(tmp_path / "hidden"), cfg, log=lambda s: None)
    with open(manifest["files"]["val"]["eval"]) as fh:
        gt = json.load(fh)
    infos = _load(manifest["files"]["val"]["maptrv2"])
    tokens = [s["token"] for s in infos["samples"] if s["frame_idx"] % SCORED_INTERVAL == 0]
    assert gt["meta"]["eval_tokens"] == tokens == list(gt["samples"])
    # what label-free test infos of these frames state: the same frames_id (has_labels / drop_empty not in it)
    assert frames_id(cfg, tokens, has_labels=False) == gt["meta"]["frames_id"] == infos["metadata"]["frames_id"]
    by_token = {s["token"]: s for s in infos["samples"]}
    pred = {"format": "kitscenes-map-eval/map-pred", "version": 1,
            "meta": {"frames_id": frames_id(cfg, tokens, has_labels=False), "has_labels": False,
                     "labels_id": "0123456789abcdef", "label_recipe": "default", "ego_frame": "road",
                     "classes": list(cfg.classes), "roi": list(cfg.roi)},
            "samples": {t: {c: [{"points": p, "score": 1.0} for p in s["annotation"][c]] for c in cfg.classes}
                        for t, s in by_token.items()}}  # every 10 Hz frame: more than are scored
    kitscenes_map_eval.validate_submission(pred)
    res = kitscenes_map_eval.evaluate(gt, pred)
    assert res.mAP == pytest.approx(1.0, abs=1e-6)
    assert res.info["pred_ignored_samples"] == len(infos["samples"]) - len(tokens) > 0
    pred["meta"]["frames_id"] = "0" * 16  # other frames: refused
    with pytest.raises(kitscenes_map_eval.FormatError, match="frames_id"):
        kitscenes_map_eval.evaluate(gt, pred)


def test_paper_recipe_stream_infos_are_its_scored_frames(tmp_path):
    """paper-v2.0.0: the stream infos hold exactly its scored frames (every 4th sample of the info list) and,
    as predictions through kitscenes-map-eval (no clipping: exact_cut false), score mAP = C-mAP = 1."""
    kitscenes_map_eval = pytest.importorskip("kitscenes_map_eval")
    _paper_build_or_skip()
    cfg = ExportConfig(workers=2, splits=("val",), city_gt=False, labels="paper-v2.0.0", chaining=_chaining())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        manifest = export(ROOTS[0], str(tmp_path / "paper"), cfg, log=lambda s: None)
    files = manifest["files"]["val"]
    infos, stream = _load(files["maptrv2"]), _load(files["stream"])
    with open(files["eval"]) as fh:
        doc = json.load(fh)
    scored = infos["metadata"]["eval_tokens"]
    assert scored == [s["token"] for s in infos["samples"]][::4] == list(doc["samples"])
    assert [s["token"] for s in stream["samples"]] == scored and doc["meta"]["exact_cut"] is False
    pred = {"format": "kitscenes-map-eval/map-pred", "version": 1,
            "meta": {k: stream["metadata"][k] for k in ("labels_id", "label_recipe", "frames_id", "has_labels")},
            "samples": {x["token"]: {c: [{"points": p, "score": 1.0, "track": t} for p, t in
                                         zip(x["annotation"][c], x["annotation_track_ids"][c])] for c in cfg.classes}
                        for x in stream["samples"]}}
    res, cres = kitscenes_map_eval.evaluate_consistency(doc, pred)
    assert res.mAP == pytest.approx(1.0, abs=1e-6) and cres.mAP == pytest.approx(1.0, abs=1e-6)
    assert not res.info["roi_clipping"]
