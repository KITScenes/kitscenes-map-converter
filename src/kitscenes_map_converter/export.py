"""The export: scenes -> per-scene records (in worker processes) -> the writers."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from kitscenes_map_converter import __version__, pickling
from kitscenes_map_converter.config import ExportConfig
from kitscenes_map_converter.records import (api_version, build_scene, check_recipe, dataset_info, lanelet2_version,
                                             open_dataset)
from kitscenes_map_converter.resume import (FAILED_LIST, ResumeStore, _versions, digest, file_digest, file_stat,
                                            key_description, read_scene_list, scene_fingerprint, write_failed_list)
from kitscenes_map_converter.scenes import check_scene_ids, plan_scenes
from kitscenes_map_converter.supervisor import CrashLimitExceeded, run_jobs
from kitscenes_map_converter.writers.evalgt import write_eval_gt, write_json
from kitscenes_map_converter.writers.infos import FORMAT_VERSION, maptrv2_infos, stream_infos_and_tracks


def output_paths(out_dir: str, cfg: ExportConfig, split: str) -> Dict[str, str]:
    """The files of one split (a converter grouping: the MapTRv2 infos only)."""
    p = cfg.prefix
    paths = {"maptrv2": os.path.join(out_dir, "maptrv2", f"{p}_map_infos_{split}.pkl")}
    if cfg.benchmark_labels:
        paths.update(
            stream=os.path.join(out_dir, "streammapnet", f"{p}_stream_infos_{split}.pkl"),
            tracks=os.path.join(out_dir, "streammapnet", f"{p}_stream_infos_{split}_gt_tracks.pkl"),
            eval=os.path.join(out_dir, "eval", f"{p}_map_gt_{split}.json"))
    return paths


def _check_out_dir(root: str, out_dir: str) -> None:
    r, o = Path(root).resolve(), Path(out_dir).resolve()
    if o == r or r in o.parents:
        raise ValueError(f"the output directory {o} is inside the dataset root {r}; write the export elsewhere")


#: The oldest KITScenes lanelet2 build the labels may come from: 1.2.3+kitscenes3 leaves the duplicate compound
#: lines out (15.6 % of the release's centerlines are duplicates with older builds).
LANELET2_MIN_BUILD = 3


def lanelet2_build(version: Optional[str]) -> Optional[int]:
    """``"1.2.3+kitscenes3"`` -> 3; None without a ``+kitscenesN`` label."""
    import re

    m = re.search(r"\+kitscenes(\d+)", version or "")
    return int(m.group(1)) if m else None


def check_lanelet2(cfg: ExportConfig) -> None:
    """Refuse a lanelet2 below the KITScenes build 3 (MissingDependencyError) and, for the label recipe, what the
    API's ``check_label_recipe`` refuses (``paper-v2.0.0``: exactly 1.2.3+kitscenes3)."""
    from kitscenes.map import MissingDependencyError, has_ml_converter

    if not has_ml_converter():
        raise MissingDependencyError("the export needs lanelet2.ml_converter: pip install \"kitscenes[map]\"")
    found = lanelet2_version()
    build = lanelet2_build(found)
    newer_base = found is not None and tuple(int(x) for x in found.split("+")[0].split(".")[:3]
                                             if x.isdigit()) > (1, 2, 3)
    if not newer_base and (build is None or build < LANELET2_MIN_BUILD):
        raise MissingDependencyError(
            f"lanelet2 {found or '(no version metadata)'}: the labels need the KITScenes build 1.2.3+kitscenes"
            f"{LANELET2_MIN_BUILD} or newer (older builds put duplicate centerlines into the labels). Install it: "
            "pip install -U \"kitscenes[map]\" (it pins the KITScenes lanelet2 wheels, "
            "https://github.com/KITScenes/Lanelet2/releases)")
    check_recipe(cfg)


def _check_chaining(cfg: ExportConfig) -> None:
    from kitscenes.map import MissingDependencyError
    from kitscenes.map import _lanelet2

    check_lanelet2(cfg)
    if cfg.chaining == "scene" and not _lanelet2.has_reusable_map_data():
        raise MissingDependencyError(
            "chaining='scene' (stable element keys, the basis of the tracks) needs the KITScenes build of lanelet2; "
            "install it with pip install -U \"kitscenes[map]\", or pass --chaining frame (keys can change from "
            "frame to frame; the tracks then match chains by shared member IDs)")


def _check_sd_maps(root: str, cfg: ExportConfig) -> None:
    """With an SD prior: the snapshot folder must hold SD maps (fail before the scenes, not in each worker)."""
    if cfg.sd_prior is None:
        return
    try:
        from kitscenes.sdmap import SDMap
        from kitscenes.sdmap._files import sd_map_files
    except ImportError as err:
        raise ValueError(f"sd_prior={cfg.sd_prior!r} needs the kitscenes API >= 0.2.0 (kitscenes.sdmap): {err}") from err
    if not hasattr(SDMap, "relations"):
        raise ValueError(f"sd_prior={cfg.sd_prior!r} needs kitscenes.sdmap.SDMap.relations (kitscenes API >= 0.2.0)")

    from kitscenes_map_converter.sdprior import sd_maps_folder

    folder = sd_maps_folder(root, cfg)
    if cfg.sd_snapshot == "scene" and cfg.sd_maps is None and cfg.repair_encoding == "auto":
        return  # scene.sd_map: the API reports a missing file per scene
    if not sd_map_files(folder):
        raise ValueError(f"sd_prior={cfg.sd_prior!r} needs the OpenStreetMap snapshots: none in {folder} "
                         "(--sd-maps DIR: a release's openstreetmap_sd_maps/ folder)")


#: Options that do not change what a label or a frame of the conversion is (only names, or what a run does).
_NOT_LABELS = ("workers", "splits", "split_definition", "scenes", "include_map_change", "include_overlap", "prefix",
               "infos_suffix")


def labels_provenance_of(cfg: ExportConfig, fingerprints: Dict[str, Dict[str, dict]],
                         city_maps: Optional[dict] = None) -> str:
    """The conversion's ``labels_provenance``: a short hex digest of everything its labels and frames can depend on
    (known before anything is converted; it keys the reuse of written splits): the
    options that affect them, the code versions (this package, the kitscenes API, lanelet2, numpy, Python, with
    the source of both packages), and the data fingerprint of every scene the command asks for, by split (before
    ``skip_scenes`` / ``skip_failed``) (and the city maps'
    with the city GT). One per conversion; every file it writes carries it next to its split's ``labels_id`` (a
    content hash of the labels, :mod:`kitscenes_map_converter.labelhash`), which does not depend on the environment."""
    settings = {k: v for k, v in cfg.to_dict().items() if k not in _NOT_LABELS}
    return digest({"settings": settings, "versions": _versions(), "scenes": fingerprints,
                   "city_maps": city_maps or {}})


def provenance(cfg: ExportConfig, labels_provenance: str) -> dict:
    """The label provenance every info file's ``metadata`` and the eval GT's ``meta`` carry (with the split's
    ``labels_id`` and the per-file ``ego_motion``, ``num_samples``, ``drop_empty`` and ``has_labels``)."""
    return {"label_recipe": cfg.labels, "use_imu": cfg.imu, "lanelet2": lanelet2_version(),
            "kitscenes_api": api_version(), "labels_provenance": labels_provenance}


def _city_map_files(ds, city_maps: Optional[str]) -> Dict[str, str]:
    """``{City: path}`` of the city maps the city GT reads (``--city-maps`` or the dataset's)."""
    if city_maps:
        folder = Path(city_maps)
        return {p.stem: str(p) for p in sorted(folder.glob("*.osm"))} if folder.is_dir() else {}
    return {city: str(p) for city, p in ds.city_maps().items()}


@dataclasses.dataclass(frozen=True)
class RunOptions:
    """How a run goes: resuming and the crash supervisor (not what is written; not in the manifest's config).

    Attributes:
        resume: Cache each scene's result and every written split under ``<out>/.resume/<key>/`` and reuse them,
            so that an interrupted run continues where it stopped with the same command (default). False: no
            cache is read or written (a crash loses the work of the run).
        fresh: Remove the cache of this configuration first: every scene is computed again.
        keep_cache: Keep the scenes' results after their split is written (default: removed then, unless the
            split has failed scenes; the split's entry, small, stays so that a rerun does not redo the split).
        drop_cache: Remove the scenes' results of every written split, also those kept for failed scenes or by
            an earlier ``keep_cache`` (e.g. the last pass of a script that ran with ``keep_cache``).
        retries: How often a scene whose worker died (segfault, OOM kill) or timed out is tried again, alone.
        scene_timeout: Seconds one scene may take before its worker is killed (None: no limit).
        max_crashes: Stop the run when this many scenes crashed their worker on every attempt (0: never stop).
        skip_scenes: Scene ids left out of the run (e.g. a curated list of scenes that crash lanelet2).
        skip_failed: Also leave out the scenes in ``<out>/failed_scenes.txt`` (those that failed before).
    """

    resume: bool = True
    fresh: bool = False
    keep_cache: bool = False
    drop_cache: bool = False
    retries: int = 2
    scene_timeout: Optional[float] = None
    max_crashes: int = 10
    skip_scenes: Tuple[str, ...] = ()
    skip_failed: bool = False

    def __post_init__(self) -> None:
        if self.retries < 0 or self.max_crashes < 0:
            raise ValueError("retries and max_crashes must be >= 0")
        if self.keep_cache and self.drop_cache:
            raise ValueError("keep_cache and drop_cache exclude each other")
        if self.scene_timeout is not None and not self.scene_timeout > 0:
            raise ValueError("scene_timeout must be > 0 (None: no limit)")


def _exclude(plan, run: RunOptions, previous_failed: Dict[str, str], log: Callable[[str], None]) -> Dict[str, str]:
    """Take the skipped scenes out of *plan*; returns ``{scene_id: reason}``."""
    skip = {sid: "--skip-scenes" for sid in run.skip_scenes}
    if run.skip_failed:
        for sid, comment in previous_failed.items():
            skip.setdefault(sid, f"--skip-failed ({FAILED_LIST}: {comment})" if comment else "--skip-failed")
    excluded = {}
    for split, scenes in plan.splits.items():
        for sid, _ in scenes:
            if sid in skip:
                excluded[sid] = skip[sid]
                log(f"EXCLUDING {split} {sid}: {skip[sid]}")
        plan.splits[split] = [(sid, folder) for sid, folder in scenes if sid not in skip]
    return excluded


def _warn_other_recipe(out_dir: str, cfg: ExportConfig, log: Callable[[str], None]) -> None:
    """Warn when *out_dir* was written with another label recipe (its ``manifest.json``): the convention is one
    OUT per recipe (``<labels_out>`` and ``<labels_out>_paper-v2.0.0``); this run redoes every split there."""
    path = os.path.join(out_dir, "manifest.json")
    try:
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh).get("config", {}).get("labels", "default")
    except (OSError, ValueError):
        return
    if old != cfg.labels:
        log(f"WARNING: {out_dir} holds labels of the recipe {old!r} ({path}); this run writes {cfg.labels!r} into it "
            f"and redoes every split (files of {old!r} it does not rewrite stay). The convention is one folder per "
            "recipe: <labels_out> for 'default', <labels_out>_paper-v2.0.0 for 'paper-v2.0.0'")


def _check_label_set(out_dir: str, cfg: ExportConfig, plan, fresh: bool, log: Callable[[str], None]) -> None:
    """Layout afmn: refuse to write into a label set made with other settings; *fresh*: remove it first."""
    from kitscenes_map_converter.writers import afmn

    conflicts = afmn.label_set_conflicts(out_dir, cfg)
    if not conflicts:
        return
    label_dir = os.path.join(out_dir, "afmn", "labels", afmn.label_set_name(cfg))
    if not fresh:
        raise ValueError(f"the label set {label_dir} holds labels made with other settings ({'; '.join(conflicts)}); "
                         "its files would mix. Use another output folder, or --fresh to replace the label set")
    removed = afmn.reset_label_set(out_dir, cfg)
    log(f"--fresh: removed the label set {label_dir} ({len(removed)} scenes; {'; '.join(conflicts)})")
    stale = sorted(f for f in os.listdir(os.path.join(out_dir, "afmn"))
                   if f.endswith(".pkl") and not any(f == os.path.basename(afmn.infos_path(out_dir, cfg, sp))
                                                    for sp in plan.splits))
    if stale:
        log(f"WARNING: infos not rewritten by this run may refer to removed label files: {', '.join(stale)}")


def export(root: str, out_dir: str, cfg: ExportConfig = ExportConfig(), *, city_maps: Optional[str] = None,
           log: Callable[[str], None] = print, run: RunOptions = RunOptions()) -> dict:
    """Write every output for the splits of *cfg*; returns the manifest (also written to ``manifest.json``).

    Args:
        root: The dataset root (``$KITSCENES_ROOT``; zips or extracted scenes). Only read.
        out_dir: Where the files go (must not be inside *root*).
        city_maps: Folder of ``<City>.osm`` city maps (default ``<root>/lanelet2_hd_maps``).
        run: Resuming and the crash supervisor (:class:`RunOptions`; default: resume, 2 retries).

    Raises:
        supervisor.CrashLimitExceeded: ``run.max_crashes`` scenes crashed on every attempt (the finished scenes
            are cached: the same call resumes).
        supervisor.WorkerStartError: a worker process could not start.
    """
    t_start = time.perf_counter()
    _check_out_dir(root, out_dir)
    _check_chaining(cfg)
    _check_sd_maps(root, cfg)
    root = os.path.abspath(root)
    ds = open_dataset(root, cfg.imu)
    plan = plan_scenes(ds, cfg)
    if run.skip_scenes:
        check_scene_ids(ds, run.skip_scenes, "--skip-scenes")
    if plan.label_free and cfg.masked_elements is not None:
        raise ValueError(f"masked_elements mask the HD map, which {', '.join(plan.label_free)} do not ship; "
                         "convert the test splits without --masked-elements")
    for split, reason in plan.skipped_splits.items():
        log(f"skip {split}: {reason}")
    for note in plan.notes:
        log(note)
    _warn_other_recipe(out_dir, cfg, log)
    if cfg.layout == "afmn":
        _check_label_set(out_dir, cfg, plan, run.fresh, log)
    # labels_id: the scenes the command asks for (before --skip-scenes / --skip-failed: a rerun that leaves out a
    # failed scene keeps the conversion, and the split as written); each split entry also records its scenes
    fingerprints = {split: {sid: scene_fingerprint(root, folder, sid) for sid, folder in scenes}
                    for split, scenes in plan.splits.items()}
    failed_list = os.path.join(out_dir, FAILED_LIST)
    previous_failed = read_scene_list(failed_list) if os.path.isfile(failed_list) else {}
    excluded = _exclude(plan, run, previous_failed, log)
    emptied = [split for split, scenes in plan.splits.items() if not scenes]
    if emptied:
        raise ValueError(f"nothing left to convert in {', '.join(emptied)}: every scene is excluded "
                         "(--skip-scenes / --skip-failed)")
    os.makedirs(out_dir, exist_ok=True)
    order = {sid: k for k, sid in enumerate(plan.scene_ids())}
    dataset = dataset_info(root, plan.split_definition)
    key_dataset = dict(dataset)
    city_map_stats = {}
    if cfg.city_gt and cfg.benchmark_labels:
        city_map_stats = {city: file_stat(str(p)) for city, p in _city_map_files(ds, city_maps).items()}
    labels_prov = labels_provenance_of(cfg, fingerprints, city_map_stats)
    dataset.update(provenance(cfg, labels_prov))
    log(f"labels_provenance {labels_prov} (label recipe {cfg.labels}, use_imu={cfg.imu}, lanelet2 {dataset['lanelet2']}, "
        f"kitscenes API {dataset['kitscenes_api']})")

    store = None
    if run.resume:
        store = ResumeStore(out_dir, key_description(root, cfg, key_dataset))
        store.open(fresh=run.fresh)
        others = store.other_keys()
        log(f"resume: cache {store.dir}" + (" (fresh)" if run.fresh else "")
            + (f"; {len(others)} other cache(s) in {store.base} (other options or versions) not used" if others else ""))

    # Memory: the main process keeps a summary per scene (counts, the city GT's positions, timing). With the
    # resume cache (default) a finished scene goes to disk at once and a split is written from the cache, one
    # scene at a time (layout afmn and the eval GT: bounded by one scene; the MapTRv2 and stream infos are one
    # pickled object each, so their samples and GT are in memory while that file is built). Without the cache
    # the records of the split being computed stay in memory until it is written.
    results: Dict[str, dict] = {}  # scene id -> summary
    memory: Dict[str, dict] = {}  # scene id -> record (no cache), until its split is written
    failed: Dict[str, str] = {}
    files: Dict[str, Dict[str, str]] = {}
    stats: Dict[str, dict] = {}
    pending: List[str] = []
    reused: List[str] = []
    n_cached = 0
    for split, scenes in plan.splits.items():
        ids = [sid for sid, _ in scenes]
        entry = store.finished_split(split, ids, labels_prov) if store is not None else None
        if entry is not None:
            files[split], stats[split] = entry["files"], entry["stats"]
            results.update(entry["summaries"])
            reused.append(split)
            if run.drop_cache:
                store.drop_scenes(split, store.scene_ids(split))
            elif not entry["failed"] and not run.keep_cache:  # left by a run stopped right after the split
                store.drop_scenes(split, ids)
            log(f"{split}: written by an earlier run ({len(ids)} scenes, labels_id {entry['stats'].get('labels_id')}; "
                "every file as "
                "written), not redone")
            continue
        pending.append(split)
        if store is not None:
            for sid in ids:
                summary = store.load_summary(split, sid, fingerprints[split][sid])
                if summary is not None:
                    results[sid] = summary
                    n_cached += 1
    jobs = [(sid, split) for split in pending for sid, _ in plan.splits[split] if sid not in results]
    n_total = sum(len(plan.splits[s]) for s in pending)
    log(f"{len(jobs)} scenes in {pending}; {cfg.workers} worker(s)"
        + (f"; {n_cached} more from the cache" if n_cached else "")
        + (f"; reused: {reused}" if reused else ""))
    counter = [n_cached]

    def records(split: str) -> Callable[[], Iterator[dict]]:
        ids = [sid for sid, _ in plan.splits[split] if sid in results]

        def scenes() -> Iterator[dict]:
            for sid in ids:
                if store is None:
                    yield memory[sid]
                    continue
                rec = store.load_scene(split, sid, fingerprints[split][sid])
                if rec is None:
                    store.drop_scenes(split, [sid])
                    raise RuntimeError(f"the cached result of {sid} ({store.dir}) cannot be read; it was removed: "
                                       "run the same command again (the scene is computed again)")
                yield rec
                rec.clear()  # the writer is done with it (it asks for the next): free it before that is loaded
                del rec
        return scenes

    def write_ready() -> None:
        while pending and all(sid in results or sid in failed for sid, _ in plan.splits[pending[0]]):
            split = pending.pop(0)
            summaries = [results[sid] for sid, _ in plan.splits[split] if sid in results]
            files[split], stats[split] = _write_split(out_dir, cfg, split, records(split), summaries, dataset, log,
                                                      has_labels=split not in plan.label_free)
            written = [r["scene_id"] for r in summaries]
            for sid in written:
                memory.pop(sid, None)
            if store is not None:
                split_failed = {sid: failed[sid] for sid, _ in plan.splits[split] if sid in failed}
                outputs = [p for p in files[split].values() if os.path.isfile(p)]
                if cfg.layout == "afmn":  # and the label cache of every scene
                    outputs += [os.path.join(files[split]["afmn_labels"], f"{sid}.pkl") for sid in written]
                store.save_split(split, {"scenes": written, "failed": split_failed, "files": files[split],
                                         "stats": stats[split], "summaries": {r["scene_id"]: r for r in summaries},
                                         "labels_provenance": labels_prov, "labels_id": stats[split]["labels_id"],
                                         "outputs": _output_records(cfg, files[split], outputs)})
                if run.drop_cache:
                    store.drop_scenes(split, store.scene_ids(split))
                elif not split_failed and not run.keep_cache:
                    store.drop_scenes(split, written)

    def done(sid: str, res: dict) -> None:
        summary = _summary(res, cfg)
        summary["fingerprint"] = fingerprints[res["output_split"]][sid]
        if store is not None:
            store.save_scene(res["output_split"], sid, res, summary)
        else:
            memory[sid] = res
        results[sid] = summary
        counter[0] += 1
        n = summary["n_frames"]
        log(f"  [{counter[0]}/{n_total}] {res['output_split']} {sid}: {n} frames, "
            f"{res['seconds']['total']:.1f} s ({1000 * res['seconds']['gt'] / max(n, 1):.1f} ms GT per frame)"
            + (f", left out: {res['skipped_frames']}" if res["skipped_frames"] else ""))

    def fail(sid: str, reason: str) -> None:
        failed[sid] = reason
        counter[0] += 1
        log(f"  FAILED {sid}: {reason}")

    def failed_entries() -> Dict[str, str]:
        split_of = {sid: split for split, scenes in plan.splits.items() for sid, _ in scenes}
        ok = set(split_of) - set(failed)
        out = {sid: c for sid, c in previous_failed.items() if sid not in ok and sid not in failed}
        out.update({sid: f"{split_of[sid]}: {reason}" for sid, reason in failed.items()})
        return out

    supervised = {"crashes": {}, "worker_max_rss_mb": None}
    write_ready()  # splits whose scenes are all cached
    if cfg.workers <= 0:  # in this process (debugging): a crash of a scene ends the run
        for sid, split in jobs:
            try:
                res = build_scene(root, sid, split, cfg)
            except Exception as err:  # one broken scene must not stop the export
                fail(sid, f"{type(err).__name__}: {err}")
            else:
                done(sid, res)
                del res
            write_ready()
    elif jobs:
        try:
            supervised = run_jobs([(sid, (root, sid, split, cfg)) for sid, split in jobs], build_scene,
                                  workers=min(cfg.workers, len(jobs)), on_done=done, on_fail=fail,
                                  retries=run.retries, timeout=run.scene_timeout, max_crashes=run.max_crashes, log=log,
                                  after=write_ready)
        except CrashLimitExceeded:
            write_failed_list(out_dir, failed_entries())
            raise
    write_ready()
    t_scenes = time.perf_counter() - t_start

    city_files = {}
    if cfg.city_gt and cfg.benchmark_labels:
        city_files = _write_city_gt(root, out_dir, cfg, plan, results, city_maps, log, store, labels_prov,
                                    city_map_stats)

    done_recs = [results[sid] for sid in sorted(results, key=lambda s: order.get(s, len(order)))]
    per_frame = [1000 * r["seconds"]["gt"] / max(r["n_frames"], 1) for r in done_recs]
    per_scene = [r["seconds"]["total"] for r in done_recs]
    failed_path = write_failed_list(out_dir, failed_entries())
    manifest = {
        "producer": {"name": "kitscenes-map-converter", "version": __version__},
        "format_version": FORMAT_VERSION,
        "config": cfg.to_dict(),
        "dataset_root": root,
        "dataset": dataset,
        "labels_provenance": labels_prov,
        "labels_id": {split: st.get("labels_id") for split, st in stats.items()},
        "frames_id": {split: st.get("frames_id") for split, st in stats.items()},
        "label_free_splits": list(plan.label_free),
        "splits": {k: [sid for sid, _ in v] for k, v in plan.splits.items()},
        "skipped_splits": plan.skipped_splits,
        "notes": plan.notes,
        "failed_scenes": {sid: failed[sid] for sid in sorted(failed, key=lambda s: order.get(s, len(order)))},
        "skipped_frames": {r["scene_id"]: r["skipped_frames"] for r in done_recs if r["skipped_frames"]},
        "stats": stats,
        "files": files,
        "city_gt": city_files,
        "timing": {
            "scenes_s": round(t_scenes, 2),
            "total_s": round(time.perf_counter() - t_start, 2),
            "gt_ms_per_frame_median": round(float(np.median(per_frame)), 2) if per_frame else None,
            "scene_s_median": round(float(np.median(per_scene)), 2) if per_scene else None,
            "per_scene": {r["scene_id"]: {k: round(v, 3) for k, v in r["seconds"].items()} | {"frames": r["n_frames"]}
                          for r in done_recs},
        },
        "run": {
            "resume": None if store is None else {"cache": store.dir, "key": store.key, "fresh": run.fresh,
                                                  "splits_reused": reused, "scenes_computed": len(jobs),
                                                  "scenes_from_cache": n_cached},
            "retries": run.retries,
            "scene_timeout_s": run.scene_timeout,
            "excluded_scenes": excluded,
            "crashes": supervised["crashes"],
            "failed_list": failed_path,
            "max_rss_mb": {"main": round(_max_rss_mb(), 1), "worker": supervised["worker_max_rss_mb"]},
        },
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def _output_records(cfg: ExportConfig, files: Dict[str, str], outputs: List[str]) -> Dict[str, dict]:
    """Per output file what a rerun checks before it reuses the split: size and SHA-256; for the AFMN infos
    (shared by the label sets of both groupings) the label set's labels_id and the samples."""
    from kitscenes_map_converter.resume import afmn_infos_check

    out = {}
    for p in outputs:
        if cfg.layout == "afmn" and p == files.get("afmn_infos"):
            from kitscenes_map_converter.writers.afmn import label_set_name

            out[p] = afmn_infos_check(p, label_set_name(cfg))
        else:
            out[p] = file_digest(p)
    return out


def _max_rss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _write_split(out_dir: str, cfg: ExportConfig, split: str, records: Callable[[], Iterable[dict]],
                 summaries: List[dict], dataset: dict, log: Callable[[str], None], has_labels: bool = True) -> tuple:
    """Write the files of one split; returns (paths, stats).

    *records* () yields the split's scene records in order, one at a time (from the resume cache: only the scene
    being written is in memory, plus what the file being built keeps of it); each output reads them once.
    *summaries* (:func:`_summary`) give the counts. Without labels (*has_labels* False: a test split) the info
    files have empty GT and no eval GT is written.
    """
    from kitscenes_map_converter.labelhash import split_labels_id

    from kitscenes_map_converter.evalframes import eval_tokens, metadata_keys

    labels_id = split_labels_id(cfg, [r["labels_digest"] for r in summaries], has_labels)
    scored = eval_tokens(cfg, [r["kept_frames"] for r in summaries])
    dataset = {**dataset, "labels_id": labels_id, **metadata_keys(cfg, scored, has_labels)}
    n_frames = sum(r["n_frames"] for r in summaries)
    gt_elements = {cls: int(sum(r["gt_elements"][cls] for r in summaries)) for cls in cfg.classes}
    sentinels = int(sum(r["sentinel_points_dropped"] for r in summaries))
    if cfg.layout == "afmn":
        from kitscenes_map_converter.writers import afmn

        paths = afmn.write_split(out_dir, cfg, split, records(), dataset)
        stats = {"scenes": len(summaries), "frames": n_frames, "samples": paths.pop("num_samples"),
                 "gt_elements": gt_elements, "sentinel_points_dropped": sentinels, "has_labels": has_labels,
                 "labels_id": labels_id, "frames_id": dataset["frames_id"], "eval_samples": len(scored)}
        log(f"{split}: {len(summaries)} scenes, {n_frames} frames -> {', '.join(paths.values())}")
        return paths, stats
    paths = output_paths(out_dir, cfg, split)
    if not has_labels:
        paths.pop("eval", None)
    for p in paths.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
    infos = maptrv2_infos(records(), cfg, split, dataset)
    pickling.dump(infos, paths["maptrv2"])
    stats = {"scenes": len(summaries), "frames": n_frames, "samples": len(infos["samples"]), "gt_elements": gt_elements,
             "sentinel_points_dropped": sentinels, "has_labels": has_labels, "labels_id": labels_id,
             "frames_id": dataset["frames_id"], "eval_samples": len(scored)}
    if cfg.sd_prior is not None:
        stats["sd_prior"] = {"snapshots": sorted({r["sd_snapshot"] for r in summaries if r["sd_snapshot"]}),
                             "empty_frames": {r["scene_id"]: r["sd_empty_frames"] for r in summaries
                                              if r["sd_empty_frames"]}}
    del infos
    if cfg.benchmark_labels:
        stream, tracks = stream_infos_and_tracks(records(), cfg, split, dataset)
        pickling.dump(stream, paths["stream"])
        pickling.dump(tracks, paths["tracks"])
        stats.update(stream_samples=len(stream["samples"]),
                     max_tracks_per_scene_and_class=stream["metadata"]["tracks"]["max_tracks_per_scene_and_class"])
        del stream, tracks
        if has_labels:
            write_eval_gt(records(), cfg, split, paths["eval"], dataset)
    log(f"{split}: {len(summaries)} scenes, {n_frames} frames -> {', '.join(paths.values())}")
    return paths, stats


def _summary(rec: dict, cfg: ExportConfig) -> dict:
    """What the main process keeps of a scene record (the split's counts, the city GT, the manifest)."""
    keep = ("scene_id", "output_split", "city", "map_changed", "origin", "skipped_frames", "seconds",
            "sentinel_points_dropped", "sd_snapshot", "sd_empty_frames", "has_labels", "ego_motion")
    out = {k: rec[k] for k in keep}
    out["n_frames"] = len(rec["frames"])
    out["gt_elements"] = {cls: sum(len(fr["gt"][cls]) for fr in rec["frames"]) for cls in cfg.classes}
    out["xy"] = np.array([fr["T_world_ego"][:2, 3] for fr in rec["frames"]], dtype=np.float64).reshape(-1, 2)
    from kitscenes_map_converter.labelhash import scene_digest

    out["labels_digest"] = scene_digest(rec, cfg)
    from kitscenes_map_converter.evalframes import kept_frames

    out["kept_frames"] = kept_frames(rec, cfg)
    return out


def _write_city_gt(root, out_dir, cfg, plan, results, city_maps, log, store=None, labels_prov=None,
                   city_map_stats=None) -> Dict[str, str]:
    from kitscenes_map_converter.writers.citygt import city_gt

    ds = open_dataset(root, cfg.imu)
    # --city-maps, or ROOT/lanelet2_hd_maps
    folder = city_maps if city_maps else "the dataset's lanelet2_hd_maps/"
    available = _city_map_files(ds, city_maps)
    by_city: Dict[str, List[dict]] = {}
    order = {sid: k for k, sid in enumerate(plan.scene_ids())}
    for r in sorted(results.values(), key=lambda r: order.get(r["scene_id"], len(order))):  # plan order
        if r["map_changed"] or not r.get("has_labels", True):
            continue  # their maps differ from the city map on purpose; test scenes have no map
        if r["city"] is None:
            log(f"city GT: scene {r['scene_id']} has no city in the scene table; not covered")
            continue
        by_city.setdefault(r["city"], []).append(r)
    out = {}
    for city, recs in sorted(by_city.items()):
        if city not in available:
            log(f"city GT: no {city}.osm in {folder}; {city} skipped")
            continue
        desc = {"scenes": sorted(r["scene_id"] for r in recs), "city_map": os.path.abspath(available[city]),
                "city_map_stat": (city_map_stats or {}).get(city), "labels_provenance": labels_prov}
        path = os.path.join(out_dir, "globalmapnet", f"{city}_gt.json")
        if store is not None and store.finished_city(city, desc) == path:
            log(f"city GT {city}: written by an earlier run ({len(recs)} scenes), not redone")
            out[city] = path
            continue
        origins = {(r["origin"]["lat"], r["origin"]["lon"]) for r in recs}
        if len(origins) != 1:
            raise ValueError(f"the scenes of {city} do not share one map origin ({sorted(origins)}); "
                             "a per-city GT needs one frame per city")
        ref = ds.scene(recs[0]["scene_id"])
        city_map = ref.load_map(available[city])
        xy = np.concatenate([r["xy"] for r in recs])
        log(f"city GT {city}: {len(recs)} scenes, extent {cfg.city_extent}")
        doc = city_gt(city, city_map, cfg, xy, sorted(r["scene_id"] for r in recs), recs[0]["origin"], log=log)
        doc["meta_info"].update(labels_provenance=labels_prov, label_recipe=cfg.labels)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_json(doc, path)
        if store is not None:
            store.save_city(city, desc, path)
        log(f"  {path}: {doc['meta_info']['counts']} in {doc['meta_info']['seconds']} s "
            f"({doc['meta_info']['tiles']} tiles)")
        out[city] = path
    return out
