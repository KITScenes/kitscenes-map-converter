"""Command line: ``kitscenes-map-converter ROOT OUT [options]``."""

from __future__ import annotations

import argparse
import sys
import warnings
from typing import List, Optional

from kitscenes_map_converter.config import (GROUPINGS, LABEL_RECIPES, LAYOUTS, MASK_MODES, PROFILES, SAMPLINGS,
                                            SCORED_INTERVAL, SD_PRIORS, ExportConfig)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="kitscenes-map-converter",
        description="Write KITScenes info and ground-truth files for vectorized map construction (MapTRv2, MapQR, "
                    "StreamMapNet, MapTracker, GlobalMapNet, kitscenes-map-eval). Reads the dataset, writes only into OUT. "
                    "Options left out take the profile's value (default profile: benchmark).")
    p.add_argument("root", help="dataset root ($KITSCENES_ROOT: data/<split>/<scene>/, zips or extracted)")
    p.add_argument("out", help="output folder (not inside the dataset root)")
    p.add_argument("--profile", choices=tuple(PROFILES), default="benchmark",
                   help="named preset: benchmark (default: road frame, MapTR classes), mapqr (MapQR's conventions: "
                        "base frame, default grouping with traffic elements, crosswalk lines, ll2_custom prefix) or "
                        "sdtagnet (mapqr with the map vertices and SDTagNet's OpenStreetMap prior) or afmn (AFMN's "
                        "infos and label caches)")
    p.add_argument("--labels", choices=LABEL_RECIPES,
                   help="label recipe: default (IMU-refined ego motion, exact cut, any lanelet2 from 1.2.3+kitscenes3 on, the pinned one: kitscenes4) or paper-v2.0.0 "
                        "(the paper-era converters' labels: poses only, the converter's own cut, lanelet2 "
                        "1.2.3+kitscenes3 exactly; profile sdtagnet: also --virtual, --sd-snapshot paper_2026-05-03)")
    p.add_argument("--no-imu", dest="use_imu", action="store_false", default=None,
                   help="open the dataset with use_imu=False: ego motion from the poses alone (paper-v2.0.0 implies it)")
    p.add_argument("--splits", nargs="+",
                   help="splits to export (default: train val), of the split definition; test and map_change_test (no "
                        "maps; with another definition: its label-free splits) get label-free test infos (no GT, "
                        "has_labels False, no eval GT); test-e2e is not a map split")
    p.add_argument("--split-definition", metavar="DEF",
                   help="the split definition: its name or a CSV file (scene_id,split; 'kitscenes splits export' "
                        "writes the default to edit). Default: v2.0.0_default_geosplit, the release folders")
    p.add_argument("--scenes", nargs="+", help="only these scene ids (exact ids; e.g. a small debug set)")
    p.add_argument("--include-map-change", action="store_true", default=None,
                   help="add the map_change_ twin of each split (default: excluded; default definition only)")
    p.add_argument("--include-overlap", action="store_true", default=None,
                   help="also export overlap_train_val as its own split (default: excluded; default definition only)")
    p.add_argument("--frame", choices=("road", "base"), help="ego frame (benchmark: road)")
    p.add_argument("--grouping", choices=GROUPINGS,
                   help="maptr (benchmark: divider, ped_crossing, boundary) or a converter grouping with traffic "
                        "elements and their edges (MapQR's layout; MapTRv2 infos only): default, m3tr, "
                        "road_border_merged, maptr_simple (the converter's MapTR grouping, raw types as classes)")
    p.add_argument("--virtual", action="store_true", default=None,
                   help="converter groupings: also write the Virtual lines (key virtual)")
    p.add_argument("--ignore-map-elevation", action="store_true", default=None,
                   help="converter groupings: flatten the map to z = 0, the base frame --flat-base-height-m above "
                        "it (poses, labels, SD prior); needs --max-height-diff 0")
    p.add_argument("--flat-base-height-m", type=float, help="base frame height above the flat map (default 2.1)")
    p.add_argument("--masked-elements", nargs="+", metavar="MODE|TYPE",
                   help=f"M3TR HD-map masking (converter groupings, MapTRv2 infos): {', '.join(MASK_MODES)}, or "
                        "converter type names / annotation keys masked as a whole")
    p.add_argument("--layout", choices=LAYOUTS,
                   help="converter groupings: maptrv2 (MapQR's annotation in the MapTRv2 infos) or afmn (AFMN's infos "
                        "with id2map and per-scene label caches)")
    p.add_argument("--te-sampling", help="points per traffic element (default: --sampling)")
    p.add_argument("--min-element-length", type=float,
                   help="converter groupings: leave out elements shorter than this (m; default 0.05)")
    p.add_argument("--z-range", nargs=2, type=float, metavar=("ZMIN", "ZMAX"),
                   help="layout afmn, 3D: the z_range the label caches name (AFMN's config; profile: -5 10)")
    p.add_argument("--infos-suffix", help="layout afmn: kitscenes_map_infos_<split><suffix>.pkl (e.g. _3d)")
    p.add_argument("--crosswalks", choices=("polygons", "lines"), help="closed rings (benchmark) or perimeter lines")
    p.add_argument("--roi", nargs="+", type=float, metavar="M",
                   help="X Y (centred box, default 60 30), XMIN YMIN XMAX YMAX, or a 6-number point_cloud_range "
                        "(z ignored), in the ego frame")
    p.add_argument("--dims", type=int, choices=(2, 3), help="GT dimensions (default 3)")
    p.add_argument("--centerline", action="store_true", default=None, help="add MapTRv2's centerline class")
    p.add_argument("--lane-segments", action="store_true", default=None,
                   help="add lane segments and their successor edges (lane_to_lane) to the info files")
    p.add_argument("--sampling", help=f"points per GT element: {', '.join(SAMPLINGS)} or fixed<N> "
                                      "(default fixed20, the MapTR preset)")
    p.add_argument("--chaining", choices=("scene", "frame"),
                   help="benchmark: scene (stable keys, needs the KITScenes build of lanelet2); mapqr: frame")
    p.add_argument("--max-height-diff", type=float,
                   help="cut away lines this far above/below the road (benchmark 4, mapqr off; 0 disables)")
    p.add_argument("--cameras", nargs="+", help="cameras per sample (default: the ring, kitscenes.CAMERA_RING_NAMES)")
    p.add_argument("--stream-interval", type=int,
                   help="the frames whose index is divisible by N in the stream infos and the tracks (default "
                        f"{SCORED_INTERVAL}, the scored frames)")
    p.add_argument("--eval-interval", type=int,
                   help=f"scored frames: per scene the frames whose index is divisible by N (default {SCORED_INTERVAL}, the "
                        "stream infos' frames; eval_tokens in every info file, exactly the eval GT's samples); the "
                        "paper recipe scores every 4th sample of the info list instead")
    p.add_argument("--drop-empty", action="store_true", default=None,
                   help="leave frames without GT out of the info files and the eval GT (default, every profile)")
    p.add_argument("--keep-empty", dest="drop_empty", action="store_false", default=None,
                   help="keep the frames without GT in the info files and the eval GT")
    p.add_argument("--frame-step", type=int, metavar="N",
                   help="converter groupings: only every N-th frame of a scene by frame index (as SDTagNet's "
                        "--frame-step; less time and memory)")
    p.add_argument("--no-city-gt", dest="city_gt", action="store_false", default=None,
                   help="skip GlobalMapNet's per-city GT")
    p.add_argument("--city-maps", default=None,
                   help="folder with <City>.osm (default: ROOT/lanelet2_hd_maps)")
    p.add_argument("--city-extent", choices=("scenes", "full"),
                   help="city GT around the exported scenes (default) or the whole city map")
    p.add_argument("--city-tile-m", type=float, help="tile size for the city conversion (default 400)")
    p.add_argument("--max-frames", type=int, metavar="N",
                   help="only the frames with an index below N of each scene (bounded test runs, as AFMN's "
                        "--max-frames)")
    p.add_argument("--workers", type=int,
                   help="worker processes, one scene each (default 4); 0: in this process, unsupervised (debugging)")
    p.add_argument("--prefix", help="file name prefix (benchmark: kitscenes, mapqr: ll2_custom)")
    sd = p.add_argument_group("SD-map prior (MapTRv2 infos only)")
    sd.add_argument("--sd-prior", choices=SD_PRIORS + ("none",),
                    help="sdtagnet: SDTagNet's 11 osm_map_* annotation keys (profile sdtagnet); none: no prior")
    sd.add_argument("--sd-maps", metavar="DIR",
                    help="folder with the OpenStreetMap snapshots (default: ROOT/openstreetmap_sd_maps)")
    sd.add_argument("--sd-snapshot",
                    help="scene (default: each scene's recording-week snapshot, through the public API); also: "
                         "paper_2026-05-03 (the SDTagNet paper run's snapshots), latest, a week (2026-W06)")
    sd.add_argument("--sd-road-height-m", metavar="M|scene",
                    help="how far below the base origin the SD map lies (default 2.1, SDTagNet's converter; scene: "
                         "the scene's road_height_m)")
    sd.add_argument("--sd-relevant-tags-only", action="store_true", default=None,
                    help="leave out SDTagNet's not-relevant tag keys (its --remove-not-relevant-keys)")
    sd.add_argument("--sd-repair-encoding", choices=("auto", "true", "false"),
                    help="default: auto for the weekly snapshots, false for paper_2026-05-03 (the text as "
                         "SDTagNet's converter read it); true / false / auto to force")
    r = p.add_argument_group("resuming and crashes (how the run goes; the files do not change)")
    r.add_argument("--no-resume", dest="resume", action="store_false",
                   help="no cache: by default each scene's result and every written split are cached under "
                        "OUT/.resume/ and the same command continues an interrupted run")
    r.add_argument("--fresh", action="store_true",
                   help="remove this configuration's cache first and compute every scene again")
    r.add_argument("--keep-cache", action="store_true",
                   help="keep the scenes' results after their split is written (default: removed then)")
    r.add_argument("--drop-cache", action="store_true",
                   help="remove the scenes' results of every written split, also those kept for failed scenes or "
                        "by --keep-cache")
    r.add_argument("--retries", type=int, default=2,
                   help="tries again, alone, a scene whose worker died (segfault, OOM kill) or timed out (default 2)")
    r.add_argument("--scene-timeout", type=float, metavar="S",
                   help="kill a worker after S seconds on one scene (then retried; default: no limit)")
    r.add_argument("--max-crashes", type=int, default=10,
                   help="stop when this many scenes crashed on every attempt (default 10; 0: never)")
    r.add_argument("--skip-scenes", nargs="+", metavar="ID|FILE", default=(),
                   help="leave out these scenes: ids, or files with one id per line ('#' comments)")
    r.add_argument("--skip-failed", action="store_true",
                   help="leave out the scenes in OUT/failed_scenes.txt (those that failed in an earlier run)")
    return p.parse_args(argv)


_RUN_ARGS = ("resume", "fresh", "keep_cache", "drop_cache", "retries", "scene_timeout", "max_crashes", "skip_scenes",
             "skip_failed")


def run_options_from_args(a: argparse.Namespace):
    """The :class:`export.RunOptions` of the command line (``--skip-scenes``: ids or files of ids)."""
    import os

    from kitscenes_map_converter.export import RunOptions
    from kitscenes_map_converter.resume import read_scene_list

    skip = []
    for item in a.skip_scenes:
        skip += list(read_scene_list(item)) if os.path.isfile(item) else [item]
    return RunOptions(resume=a.resume, fresh=a.fresh, keep_cache=a.keep_cache, drop_cache=a.drop_cache,
                      retries=a.retries,
                      scene_timeout=a.scene_timeout, max_crashes=a.max_crashes, skip_scenes=tuple(skip),
                      skip_failed=a.skip_failed)


_TUPLES = ("splits", "scenes", "cameras", "masked_elements", "z_range")


def config_from_args(a: argparse.Namespace) -> ExportConfig:
    """The profile's config with the options given on the command line."""
    skip = {"root", "out", "profile", "city_maps", "roi", "max_height_diff", "sd_prior", "sd_road_height_m",
            "sd_repair_encoding", *_RUN_ARGS}
    over = {k: (tuple(v) if k in _TUPLES else v) for k, v in vars(a).items() if k not in skip and v is not None}
    if a.max_height_diff is not None:
        over["max_height_diff"] = a.max_height_diff or None
    if a.sd_prior is not None:
        over["sd_prior"] = None if a.sd_prior == "none" else a.sd_prior
    if a.sd_road_height_m is not None:
        over["sd_road_height_m"] = None if a.sd_road_height_m == "scene" else float(a.sd_road_height_m)
    if a.sd_repair_encoding is not None:
        over["sd_repair_encoding"] = {"auto": "auto", "true": True, "false": False}[a.sd_repair_encoding]
    if a.roi is not None:
        if len(a.roi) == 2:
            over["roi"] = (-a.roi[0] / 2, -a.roi[1] / 2, a.roi[0] / 2, a.roi[1] / 2)
        elif len(a.roi) in (4, 6):
            r = a.roi
            over["roi"] = tuple(r) if len(r) == 4 else (r[0], r[1], r[3], r[4])
        else:
            raise ValueError("--roi takes 2, 4 or 6 numbers")
    return ExportConfig.profile(a.profile, **over)


def main(argv: Optional[List[str]] = None) -> int:
    from kitscenes.map import MissingDependencyError

    from kitscenes_map_converter.export import export

    from kitscenes_map_converter.supervisor import CrashLimitExceeded, WorkerStartError

    a = parse_args(argv)
    try:
        cfg = config_from_args(a)
        run = run_options_from_args(a)
    except (OSError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module="kitscenes.map.scene_map")
            manifest = export(a.root, a.out, cfg, city_maps=a.city_maps, log=lambda s: print(s, flush=True), run=run)
    except (MissingDependencyError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    except (CrashLimitExceeded, WorkerStartError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("interrupted" + ("; the same command continues where this run stopped" if run.resume else ""),
              file=sys.stderr)
        return 130
    print_summary(manifest, a.out)
    return 1 if manifest["failed_scenes"] else 0


def _nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def print_summary(manifest: dict, out: str) -> None:
    """The end of a run: time, reuse, crashes, failed and excluded scenes."""
    t, r = manifest["timing"], manifest.get("run", {})
    res = r.get("resume")
    print(f"done in {t['total_s']} s; GT {t['gt_ms_per_frame_median']} ms per frame (median); "
          f"manifest: {out}/manifest.json")
    samples = {split: st["samples"] for split, st in manifest["stats"].items()}
    if samples:
        line = "samples: " + ", ".join(f"{split} {n}" for split, n in samples.items())
        if manifest["config"].get("layout") == "afmn":  # AFMN's configs read every 5th (interval=5)
            line += "; at AFMN's interval=5: " + ", ".join(f"{split} {len(range(0, n, 5))}"
                                                           for split, n in samples.items())
        elif manifest["config"].get("grouping") == "maptr":
            line += ("; stream infos (every " + _nth(manifest["config"]["stream_interval"]) + "): "
                     + ", ".join(f"{split} {st.get('stream_samples')}" for split, st in manifest["stats"].items()))
        print(line)
    if res and (res["scenes_from_cache"] or res["splits_reused"]):
        print(f"resumed: {res['scenes_computed']} scenes computed, {res['scenes_from_cache']} from the cache"
              + (f", splits not redone: {', '.join(res['splits_reused'])}" if res["splits_reused"] else ""))
    survived = {sid: c for sid, c in r.get("crashes", {}).items() if sid not in manifest["failed_scenes"]}
    if survived:
        print(f"{len(survived)} scene(s) crashed and succeeded on a retry: "
              + ", ".join(f"{sid} ({c[0]['reason']})" for sid, c in survived.items()))
    if r.get("excluded_scenes"):
        print(f"WARNING: {len(r['excluded_scenes'])} scene(s) EXCLUDED: "
              + ", ".join(f"{sid} ({why})" for sid, why in r["excluded_scenes"].items()))
    if manifest["failed_scenes"]:
        print(f"FAILED: {len(manifest['failed_scenes'])} scene(s), left out of the files:", file=sys.stderr)
        for sid, why in manifest["failed_scenes"].items():
            print(f"  {sid}: {why}", file=sys.stderr)
        print(f"listed in {r.get('failed_list') or out + '/failed_scenes.txt'}: the same command retries them, "
              "--skip-failed leaves them out", file=sys.stderr)
