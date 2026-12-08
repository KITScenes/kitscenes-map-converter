"""Interrupted, resumed and crashing runs on a real KITScenes copy give the files of an uninterrupted run.

The command line in subprocesses: a run is killed (SIGKILL, no clean-up) mid-split or after its first split and
resumed with the same command; worker crashes come from the supervisor's test hook. Skipped without data.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import CITY_MAPS, ROOT_EXTRACTED
from kitscenes_map_converter.supervisor import CRASH_HOOK_ENV

pytestmark = pytest.mark.skipif(not ROOT_EXTRACTED, reason="no KITScenes test set (KITSCENES_TESTSET)")
ROOT = ROOT_EXTRACTED
#: Not compared byte for byte: the run's records (paths, timing, cache) and the list of failed scenes.
RUN_FILES = {"manifest.json", "failed_scenes.txt"}


def _cmd(out, *args):
    return [sys.executable, "-m", "kitscenes_map_converter", ROOT, str(out), "--splits", "train", "val", *args]


def _run(out, *args, env=None, expect=0):
    proc = subprocess.run(_cmd(out, *args), capture_output=True, text=True, env={**os.environ, **(env or {})},
                          timeout=900)
    assert proc.returncode == expect, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout + proc.stderr


def _kill_when(out, *args, ready):
    """Start a run, SIGKILL it as soon as ``ready(out)``; returns its output so far."""
    proc = subprocess.Popen(_cmd(out, *args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    end = time.monotonic() + 600
    while not ready(Path(out)):
        assert proc.poll() is None, f"the run ended before it was killed:\n{proc.stdout.read()[-3000:]}"
        assert time.monotonic() < end
        time.sleep(0.05)
    proc.send_signal(signal.SIGKILL)
    log = proc.communicate(timeout=60)[0]
    assert proc.returncode == -signal.SIGKILL
    assert not (Path(out) / "manifest.json").exists()
    return log


def _cached_scenes(out, split):
    return list(Path(out).glob(f".resume/*/scenes/{split}/*.pkl"))


def _normalized_json(path, out):
    doc = json.loads(Path(path).read_text().replace(str(out), "<OUT>"))
    if "meta_info" in doc:  # GlobalMapNet city GT: its conversion time
        doc["meta_info"].pop("seconds", None)
    doc.pop("created_at", None)  # AFMN label manifest
    return doc


def assert_same_files(a, b):
    """Every output of *a* and *b* byte-identical; the manifests equal but for the run, the timing and workers."""
    def files(root):
        return {p.relative_to(root).as_posix() for p in Path(root).rglob("*")
                if p.is_file() and ".resume" not in p.parts and p.name not in RUN_FILES}

    fa, fb = files(a), files(b)
    assert fa == fb and fa
    differ = []
    for rel in sorted(fa):
        if (Path(a) / rel).read_bytes() == (Path(b) / rel).read_bytes():
            continue
        if rel.endswith(".json") and _normalized_json(Path(a) / rel, a) == _normalized_json(Path(b) / rel, b):
            continue  # only the time of the run differs (city GT seconds, AFMN label manifest created_at)
        differ.append(rel)
    assert not differ, f"files differ: {differ}"
    ma, mb = (_normalized_json(Path(x) / "manifest.json", x) for x in (a, b))
    for m in (ma, mb):
        m.pop("run"), m.pop("timing"), m["config"].pop("workers")
    assert ma == mb


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("resume")


def _city_args():
    if CITY_MAPS:
        return ["--city-maps", CITY_MAPS]
    if os.path.isdir(os.path.join(ROOT, "lanelet2_hd_maps")):
        return []
    return ["--no-city-gt"]


@pytest.fixture(scope="module")
def reference(work):
    """Uninterrupted runs: the benchmark (with the city GT) and AFMN's 3D layout."""
    bench, afmn = work / "ref_benchmark", work / "ref_afmn"
    _run(bench, "--workers", "2", *_city_args())
    _run(afmn, "--profile", "afmn", "--infos-suffix", "_3d", "--workers", "2")
    return {"benchmark": bench, "afmn": afmn}


def test_rerun_of_a_finished_run_redoes_nothing(reference, work):
    out = work / "rerun"
    _run(out, "--workers", "2", "--no-city-gt")
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.pkl") if ".resume" not in p.parts}
    log = _run(out, "--workers", "2", "--no-city-gt")
    assert "train: written by an earlier run" in log and "val: written by an earlier run" in log
    assert {p: p.stat().st_mtime_ns for p in before} == before  # not rewritten
    assert not _cached_scenes(out, "*")  # the scenes' results are removed once their split is written
    log = _run(out, "--workers", "2", "--no-city-gt", "--fresh", "--keep-cache")
    assert "written by an earlier run" not in log and "(fresh)" in log
    m = json.loads((out / "manifest.json").read_text())
    assert m["run"]["resume"]["scenes_computed"] == 5 and m["run"]["resume"]["fresh"]
    assert len(_cached_scenes(out, "*")) == 5  # --keep-cache
    log = _run(out, "--workers", "2", "--no-city-gt", "--drop-cache")
    assert "val: written by an earlier run" in log and not _cached_scenes(out, "*")
    assert "samples: train 570, val 320; stream infos (every 4th): train 144, val 80" in log


def test_killed_mid_split_resumes(reference, work):
    out = work / "killed_mid_split"
    _kill_when(out, "--workers", "1", *_city_args(), ready=lambda o: len(_cached_scenes(o, "train")) >= 1)
    assert not list(out.glob("maptrv2/*.pkl"))  # killed before the first split was written
    n_cached = len(_cached_scenes(out, "train"))
    log = _run(out, "--workers", "2", *_city_args())  # resumes with other workers too
    assert f"{n_cached} more from the cache" in log
    m = json.loads((out / "manifest.json").read_text())
    assert m["run"]["resume"]["scenes_from_cache"] == n_cached and m["run"]["resume"]["scenes_computed"] == 5 - n_cached
    assert_same_files(reference["benchmark"], out)


def test_killed_after_a_split_resumes_afmn(reference, work):
    out = work / "killed_afmn"
    args = ("--profile", "afmn", "--infos-suffix", "_3d", "--workers", "1")
    _kill_when(out, *args, ready=lambda o: bool(list(o.glob(".resume/*/splits/train.pkl"))))
    log = _run(out, *args)
    assert "train: written by an earlier run (3 scenes, labels_id " in log
    m = json.loads((out / "manifest.json").read_text())
    assert m["run"]["resume"]["splits_reused"] == ["train"] and m["stats"]["train"]["scenes"] == 3
    assert_same_files(reference["afmn"], out)


def test_crashing_scene_failed_skipped_and_retried(reference, work):
    out = work / "crash"
    import kitscenes

    bad = sorted(s.id for s in kitscenes.open(ROOT).filter(splits="val"))[0]
    crash = {CRASH_HOOK_ENV: f"{bad}=segv"}
    # every attempt crashes: the run goes on, the scene is failed (exit 1) and listed
    log = _run(out, "--workers", "2", "--no-city-gt", "--retries", "1", env=crash, expect=1)
    assert "retrying it alone" in log and "FAILED: 1 scene(s)" in log and "--skip-failed" in log
    m = json.loads((out / "manifest.json").read_text())
    assert list(m["failed_scenes"]) == [bad] and "SIGSEGV" in m["failed_scenes"][bad]
    assert [c["attempt"] for c in m["run"]["crashes"][bad]] == [1, 2]
    assert bad not in m["splits"]["val"] or m["stats"]["val"]["scenes"] == 1
    assert (out / "failed_scenes.txt").read_text().count(bad) == 1
    assert not _cached_scenes(out, "train") and len(_cached_scenes(out, "val")) == 1  # kept for the retry
    # --skip-failed: left out, the val split as written stays (nothing to redo), exit 0
    log = _run(out, "--workers", "2", "--no-city-gt", "--skip-failed", env=crash)
    assert f"EXCLUDING val {bad}" in log and "val: written by an earlier run" in log and "EXCLUDED" in log
    m = json.loads((out / "manifest.json").read_text())
    assert bad in m["run"]["excluded_scenes"] and not m["failed_scenes"] and bad not in m["splits"]["val"]
    assert (out / "failed_scenes.txt").exists()  # still listed: it was not tried
    # the same command without --skip-failed retries it; it crashes once (OOM-style) and succeeds alone
    log = _run(out, "--workers", "2", "--no-city-gt", env={CRASH_HOOK_ENV: f"{bad}=kill@1"})
    assert "1 more from the cache" in log and "succeeded on a retry" in log
    m = json.loads((out / "manifest.json").read_text())
    assert not m["failed_scenes"] and "SIGKILL" in m["run"]["crashes"][bad][0]["reason"]
    assert not (out / "failed_scenes.txt").exists()
    ref = work / "ref_benchmark_nocity"
    _run(ref, "--workers", "2", "--no-city-gt", "--no-resume")
    assert not (ref / ".resume").exists()
    assert_same_files(ref, out)


def _load(path):
    import pickle

    with open(path, "rb") as fh:
        return pickle.load(fh)


def test_max_frames_and_label_set_settings(reference, work):
    """--max-frames N: the first N frames of each scene (as AFMN's option); a label set made with other
    settings is refused, --fresh replaces it."""
    import numpy as np

    out = work / "max_frames"
    args = ("--profile", "afmn", "--infos-suffix", "_3d", "--workers", "2")
    log = _run(out, *args, "--max-frames", "20")
    assert "samples: train 60, val 40; at AFMN's interval=5: train 12, val 8" in log
    m = json.loads((out / "manifest.json").read_text())
    assert m["config"]["max_frames"] == 20 and not m["skipped_frames"]
    for split in ("train", "val"):
        full = _load(reference["afmn"] / "afmn" / f"kitscenes_map_infos_{split}_3d.pkl")["samples"]
        part = _load(out / "afmn" / f"kitscenes_map_infos_{split}_3d.pkl")["samples"]
        want = [s for s in full if s["frame_idx"] < 20]
        assert [s["token"] for s in part] == [s["token"] for s in want]
        assert all(s["next"] == -1 for s in part if s["frame_idx"] == 19)
        for sid in {s["scene_id"] for s in part}:
            rel = f"afmn/labels/default_100x50_3d_v1/{sid}.pkl"
            a, b = _load(reference["afmn"] / rel)["frames"], _load(out / rel)["frames"]
            assert sorted(b) == [i for i in sorted(a) if i < 20]
            for i in b:
                assert a[i].keys() == b[i].keys()
                for k in a[i]:
                    if not k.startswith("_"):
                        assert all(np.array_equal(x, y) for x, y in zip(a[i][k], b[i][k]))
    # other point counts into the same label set: refused (exit 2), --fresh replaces it
    proc = subprocess.run(_cmd(out, *args, "--max-frames", "20", "--sampling", "fixed30"), capture_output=True,
                          text=True)
    assert proc.returncode == 2 and "made with other settings" in proc.stderr and "n_points_lanes" in proc.stderr
    log = _run(out, *args, "--max-frames", "20", "--sampling", "fixed30", "--fresh")
    assert "--fresh: removed the label set" in log
    labels = _load(next((out / "afmn/labels/default_100x50_3d_v1").glob("*.pkl")))
    assert labels["n_points_lanes"] == 30


def test_other_options_into_the_same_folder_redo_the_split(work):
    """Run A, B (other options, same file names), A again into one folder: the third run redoes A."""
    out = work / "same_names"
    args = ("--splits", "val", "--workers", "2", "--no-city-gt")
    proc = lambda *a: subprocess.run([sys.executable, "-m", "kitscenes_map_converter", ROOT, str(out), *args, *a],
                                     capture_output=True, text=True, timeout=900)
    for extra in ((), ("--centerline",), ()):
        res = proc(*extra)
        assert res.returncode == 0, res.stderr[-2000:]
        assert "written by an earlier run" not in res.stdout
    d = _load(out / "maptrv2" / "kitscenes_map_infos_val.pkl")
    m = json.loads((out / "manifest.json").read_text())
    assert list(d["samples"][0]["annotation"]) == ["divider", "ped_crossing", "boundary"]
    assert not m["config"]["centerline"] and d["metadata"]["labels_id"] == m["labels_id"]["val"]
    assert "written by an earlier run" in proc().stdout  # now unchanged: reused


def _symlinked_scene(src_root, dst_root, split, scene_id):
    """A copy of one scene made of symlinks into *src_root* (never written): files can be replaced in the copy."""
    src = Path(src_root) / "data" / split / scene_id
    for path in src.rglob("*"):
        if path.is_file():
            dst = Path(dst_root) / "data" / split / scene_id / path.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(path)


def test_in_place_data_change_is_picked_up(work):
    """The cache follows the scene's data fingerprint (poses, calibration, map, ...), not only the root path."""
    root = work / "linked_root"
    sid = "17a14cb5-4d50-727b-ae2a-5c15d88be042"
    _symlinked_scene(ROOT, root, "val", sid)
    out = work / "in_place"
    cmd = [sys.executable, "-m", "kitscenes_map_converter", str(root), str(out), "--splits", "val", "--workers", "1",
           "--no-city-gt", "--keep-cache"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stderr[-2000:]
    first = json.loads((out / "manifest.json").read_text())
    calib = root / "data" / "val" / sid / "calibration" / "calib.json"
    text = calib.read_text()
    calib.unlink()  # the symlink, not the copy's file
    calib.write_text(text)  # same content, new file: an in-place replacement
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stderr[-2000:]
    m = json.loads((out / "manifest.json").read_text())
    assert m["labels_provenance"] != first["labels_provenance"] and "written by an earlier run" not in res.stdout
    assert m["labels_id"] == first["labels_id"]  # the same content: the same labels
    assert m["run"]["resume"]["scenes_computed"] == 1 and m["run"]["resume"]["scenes_from_cache"] == 0
