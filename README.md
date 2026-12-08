# kitscenes-map-converter

Writes the info and ground-truth files that vectorized map-construction projects read, from the
[KITScenes API](https://github.com/KIT-MRT/kitscenes):

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [kitscenes-map-perception](https://github.com/KITScenes/kitscenes-map-perception) (every map-perception project, one setup) · [all KITScenes repositories](https://github.com/KITScenes)

| Output | For | File |
| --- | --- | --- |
| MapTRv2 "AV2 offline" infos | MapTRv2, MapQR, MapTR (v1 detector on the v2 code base), with a thin dataset subclass | `maptrv2/kitscenes_map_infos_<split>.pkl` |
| StreamMapNet-style infos | StreamMapNet, MapTracker, GlobalMapNet, HRDX | `streammapnet/kitscenes_stream_infos_<split>.pkl` |
| MapTracker GT tracks (ID-based) | MapTracker (training and C-mAP) | `streammapnet/kitscenes_stream_infos_<split>_gt_tracks.pkl` |
| kitscenes-map-eval GT | [kitscenes-map-eval](https://github.com/KITScenes/kitscenes-map-eval) (Chamfer AP) | `eval/kitscenes_map_gt_<split>.json` |
| GlobalMapNet city GT | GlobalMapNet (global map GT, GAP) | `globalmapnet/<City>_gt.json` |
| Manifest | producer, settings, versions, counts, skipped scenes and frames, timing, the run (resume, crashes, failed and excluded scenes) | `manifest.json` (and `failed_scenes.txt` when scenes failed) |

It is the one converter of the KITScenes map-construction ports: a project's own conventions (frame, classes,
crosswalks, file names) are a named **profile** of the same options (`--profile mapqr`, see [Profiles](#profiles)),
so every port reads the same frames, cameras and tokens as the benchmark.

Only pickles and JSON. **No images are copied, and no paths are written**: a sample names its camera images
(`split`, `scene_id`, `frame_idx` and the camera names, the keys of `cams`), and K is at full resolution (the
release calibration, `scene.files.rig_original`, also from a copy with downscaled images: `kitscenes transcode`,
`kitscenes download --images half`; the infos are the same for every copy). The
training loaders read the JPEGs through the kitscenes API, `kitscenes.open(data_root).scene(scene_id)
.frame(frame_idx).image_bytes(camera)`, so **the kitscenes API is a training dependency** and one file works for
every copy of the release, extracted or zipped (`data_root` in the project's config says which copy).
[kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d) is that loading for mmdet3d trainings, mmcv 1.x and OpenMMLab 2.x (reader, decoding on the GPU and the replay of
the image augmentations), see [Training](#training-reading-the-images).

**In short**

- One command writes the info files of the map-construction projects and the eval GT of kitscenes-map-eval: `kitscenes-map-converter $KITSCENES_ROOT ./kitscenes_maps`.
- A **profile** holds a project's conventions (`benchmark`, the default; `mapqr`, `sdtagnet`, `afmn`). A **label recipe** says how labels are made: `default` for new work, `paper-v2.0.0` to reproduce the paper's labels.
- The outputs hold no images and no paths. Training reads the images through the kitscenes API, with [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d).
- The ego frame is the road frame. The split is the default `v2.0.0_default_geosplit`; the scored frames are every 4th frame of a scene (2.5 Hz).
- Long runs resume after an interruption and retry scenes whose worker crashed.

Where it sits in the map benchmark: [the pipeline in the API docs](https://github.com/KIT-MRT/kitscenes/blob/main/docs/maps.md#the-map-benchmark-pipeline).

## Install

Python >= 3.9. Install the kitscenes API with its map extra first (it pins the KITScenes lanelet2 build,
`1.2.3+kitscenes4` with API 0.2.0, `kitscenes.map.LANELET2_BUILD`), then this package. **The converter needs a
KITScenes lanelet2 build, `1.2.3+kitscenes3` or newer** (exit 2 otherwise). The default label recipe takes any of them; `--labels paper-v2.0.0` needs exactly `1.2.3+kitscenes3`
(`kitscenes.map.LANELET2_PAPER_BUILD`; exit 2 otherwise, the API's `check_label_recipe` prints the install command,
e.g. `pip install "lanelet2 @ https://github.com/KITScenes/Lanelet2/releases/download/1.2.3-kitscenes3/lanelet2-1.2.3%2Bkitscenes3-cp312-cp312-manylinux_2_31_x86_64.whl"`
for Python 3.12; install it after the API, in a separate environment for the paper labels):

```bash
pip install "kitscenes[map] @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0"   # or pip install -e "<checkout>[map]"
pip install "kitscenes-map-converter @ git+https://github.com/KITScenes/kitscenes-map-converter.git@v0.2.0"   # or pip install -e .
pip install "kitscenes-map-eval @ git+https://github.com/KITScenes/kitscenes-map-eval.git@v0.2.0"   # only for the round-trip tests / evaluation
```

Training environments do not need this package (nor lanelet2): they read the images with kitscenes-mmdet3d
(see [Training](#training-reading-the-images)).

## Usage

```bash
kitscenes-map-converter $KITSCENES_ROOT ./kitscenes_maps                # benchmark: train and val, all outputs
kitscenes-map-converter $KITSCENES_ROOT ./out --centerline --workers 16   # MapTRv2 with centerlines
kitscenes-map-converter $KITSCENES_ROOT ./gen_labels --profile mapqr --workers 16
# -> gen_labels/maptrv2/ll2_custom_map_infos_{train,val}.pkl (MapQR's ann_root: gen_labels/maptrv2/)
python -m kitscenes_map_converter $KITSCENES_ROOT ./out                   # the same without the script
kitscenes-map-converter $KITSCENES_ROOT ./out --roi 100 50 --stream-interval 4
kitscenes-map-converter $KITSCENES_ROOT ./out --splits train val test         # + label-free test infos
kitscenes-map-converter $KITSCENES_ROOT ./out --split-definition my_split.csv --splits train holdout   # your own split
kitscenes-map-converter $KITSCENES_ROOT ./gen_labels --profile sdtagnet --labels paper-v2.0.0 \
    --sd-maps <release>/openstreetmap_sd_maps                                 # the SDTagNet paper run's labels
```

```python
from kitscenes_map_converter import ExportConfig, export

manifest = export("/data/kitscenes", "./out", ExportConfig(splits=("train", "val"), workers=16))
manifest = export("/data/kitscenes", "./gen_labels", ExportConfig.profile("mapqr", workers=16))
```

The dataset root is only read; the output folder must not be inside it. Options (`kitscenes-map-converter -h`;
an option left out takes the profile's value, the defaults below are the `benchmark` profile's):

| Option | Default | |
| --- | --- | --- |
| `--profile` | `benchmark` | named preset of the options below, see [Profiles](#profiles) |
| `--labels` | `default` | label recipe: `default` or `paper-v2.0.0` (the labels the paper's models were trained on), see [Label recipes](#label-recipes) |
| `--no-imu` | IMU on | open the dataset with `use_imu=False`: the ego motion (poses, `e2g_*`, labels) from `poses.txt` alone, not refined with the gyro (`paper-v2.0.0` implies it) |
| `--splits` | `train val` | splits of the split definition; with the default, the release folders (`kitscenes.splits.scene_table()`), a split's scenes those in its folder on disk. **`test` and `map_change_test` ship no maps: they get label-free test infos** ([below](#test-infos-without-labels)); `test-e2e` is not a map split (exit 2; see kitscenes-e2e). A requested split without any scene is an error (exit 2) |
| `--split-definition` | `v2.0.0_default_geosplit` | a split definition: its name or a CSV file `scene_id,split` (`kitscenes splits export my_split.csv` writes the default to edit; the API's docs, Split definitions). Its splits name the output files; a split's scenes are the definition's that are on disk, read from their release folders. A split of labelled scenes gets labels, a label-free one test infos, test-e2e scenes are refused. Every info file and eval GT records `split_definition` (`{name, id}`) |
| `--scenes` | all | only these scene ids, matched exactly (not as prefixes); an id that is not a scene of the requested splits on disk is an error (exit 2, the message names the split it is in, or the full id for a prefix) |
| `--include-map-change` | off | add the `map_change_` twin of each split (flagged `map_changed`); their maps differ from the road on purpose. Default definition only (exit 2 with another: it decides) |
| `--include-overlap` | off | also export `overlap_train_val` (between train and val) as its own split. Default definition only |
| `--frame` | `road` | ego frame of poses, extrinsics and GT: `road` or `base` (the vehicle base frame on the roof) |
| `--grouping` | `maptr` | `maptr`: the benchmark classes; `default`, `m3tr`, `road_border_merged`, `maptr_simple`: the converter's line types and traffic elements with their edges (MapQR's layout, [below](#converter-groupings-mapqrs-layout)); only the MapTRv2 infos (or `--layout afmn`) are written. `maptr_simple` is the converter's own MapTR grouping (`getMapTRDefaultSimpleGrouping`, the API's `"maptr"`: lane markings chained into `divider`, road borders with curbstones and fences into `road_border`) with its raw types as keys, not the benchmark preset |
| `--virtual` | off | converter groupings: also write the converter's `Virtual` lines (key `virtual`) |
| `--ignore-map-elevation` | off | converter groupings: the map flattened to z = 0 and the base frame `--flat-base-height-m` (default 2.1) above it, for poses (`e2g_*`), labels and the SD prior (SDTagNet's option, also with `--profile mapqr`; see [Profiles](#profiles)); needs `--max-height-diff 0` |
| `--masked-elements MODE\|TYPE ...` | none | M3TR's HD-map masking in the MapTRv2 infos, [below](#hd-map-masking-m3tr) |
| `--layout` | `maptrv2` | converter groupings: `maptrv2`, or `afmn` (AFMN's infos with `id2map` and per-scene label caches, [below](#afmn-layout)) |
| `--crosswalks` | `polygons` | closed rings, one per crossing, or the converter's perimeter `lines` |
| `--roi X Y` / `XMIN YMIN XMAX YMAX` | `60 30` | the GT box in the ego frame (x forward, y left); 6 numbers: a `point_cloud_range` (z ignored) |
| `--dims` | `3` | 3D GT (MapTRv2 `code_size=3`, kitscenes-map-eval default) or 2D |
| `--centerline` | off | MapTRv2's 4th class |
| `--lane-segments` | off | add `lane_segments` (lane centerlines between branch points, cut to the box), `lane_segment_keys` and `lane_to_lane` ((E, 2) int64: segment j follows segment i) to the samples of the info files (topology-aware models, e.g. LaneGraph / TopoNet-style) |
| `--sampling` | `fixed20` | points per element: `fixed<N>` (N points evenly along the arc length; the preset's 20), `adaptive` (map vertices, `Adaptive(0.05, 5)`), `vertices` |
| `--te-sampling` | `--sampling` | the same for traffic elements (converter groupings) |
| `--min-element-length M` | `0.05` | converter groupings: elements shorter than this are left out (after dropping vertices that are the map's no-value marker, ~-3.4e38, or not finite) |
| `--chaining` | `scene` | chains built once per scene (stable keys, the tracks' basis) or per `frame` |
| `--max-height-diff` | `4` | the preset's height filter (lines on another level, e.g. a bridge, cut away); `0` disables |
| `--cameras` | the 6 ring cameras | `kitscenes.CAMERA_RING_NAMES`: front, front_left, front_right, rear, rear_left, rear_right (the order the ports' checkpoints use) |
| `--stream-interval` | `4` | the frames whose index is divisible by N in the stream infos and the tracks (10 Hz -> 2.5 Hz; MapTracker on AV2 used 4); the default is `config.SCORED_INTERVAL`, the same constant as the scored frames |
| `--eval-interval` | `4` | the scored frames: per scene the frames whose index is divisible by N (2.5 Hz, the stream infos' frames; `config.SCORED_INTERVAL`), see [Scored frames](#scored-frames); `paper-v2.0.0` scores every 4th sample of the info list instead (an explicit other value is refused) |
| `--drop-empty` / `--keep-empty` | **on**, every profile | leave the frames without any GT element out of the info files **and the eval GT** (every split with labels: train and val alike; MapTracker asserts GT in every sample; `metadata.drop_empty` records it); `prev`/`next` then link the kept frames, across the gap (the poses make the step exact; the time step is a multiple of the interval there). `--keep-empty` keeps them. Layout `afmn`: a frame without any element of the grouping (both groupings of one AFMN infos file must keep the same frames, else the second run stops: then convert both with `--keep-empty`). Test infos keep every frame |
| `--frame-step N` | `1` | converter groupings: only every N-th frame of a scene by frame index (`index % N == 0`), computed only for those (as SDTagNet's `--frame-step`: less time and memory). The benchmark outputs have `--stream-interval` / `--eval-interval` instead (with `--grouping maptr` it is refused) |
| `--city-maps DIR` | `ROOT/lanelet2_hd_maps` | the `<City>.osm` city maps; `--no-city-gt` skips the city GT |
| `--city-extent` | `scenes` | city GT around the exported scenes, or `full` (the whole city map; slow) |
| `--workers` | `4` | worker processes (one scene each), supervised ([below](#long-runs-resuming-crashes-memory)); `0`: in the main process, unsupervised (debugging) |
| `--prefix` | `kitscenes` | file name prefix |
| `--sd-prior` | none | `sdtagnet`: SDTagNet's OpenStreetMap SD prior (the 11 `osm_map_*` keys) in the MapTRv2 infos' `annotation`, see [SD-map prior](#sd-map-prior-sdtagnet) |
| `--sd-maps DIR` | `ROOT/openstreetmap_sd_maps` | the release's SD snapshots (weekly `<City>_<YYYY>-W<ww>.osm.pbf`, `paper_2026-05-03/<City>.osm`) |
| `--sd-snapshot` | `scene` | `scene`: each scene's recording-week snapshot (the scene table's `sd_snapshot`), read through the public API (`scene.sd_map`, or `scene.load_sd_map` of the file in `--sd-maps`). Also: `paper_2026-05-03` (the 2026-05-03 Overpass snapshots of the SDTagNet paper run, set by `--profile sdtagnet --labels paper-v2.0.0`; see below), `latest`, a week (`2026-W06`) |
| `--sd-road-height-m M\|scene` | `2.1` | how far below the base origin the SD map is put (SDTagNet's converter: 2.1 m); `scene`: the scene's `road_height_m` (2.04-2.055 m) |
| `--sd-relevant-tags-only` | off | leave out SDTagNet's not-relevant tag keys (names, refs, sources, ...) |
| `--sd-repair-encoding` | per snapshot | `auto` for the weekly snapshots (correct UTF-8, left as is), `false` for `paper_2026-05-03` (its double-encoded text, `StraÃŸe`, as SDTagNet's converter read it); `true` / `false` / `auto` to force |
| `--z-range ZMIN ZMAX` | profile `afmn`: `-5 10` | layout `afmn`, 3D: the `z_range` the label caches name (AFMN's config) |
| `--infos-suffix` | none | layout `afmn`: `kitscenes_map_infos_<split><suffix>.pkl` (AFMN's 3D runs: `_3d`) |
| `--max-frames N` | all | only the frames with an index below N of each scene (bounded test runs, as AFMN's `--max-frames`); in the manifest's config and the resume key when set |

Resuming and crashes (how a run goes; the files are the same), see [Long runs](#long-runs-resuming-crashes-memory):

| Option | Default | |
| --- | --- | --- |
| `--no-resume` | resume on | no cache under `OUT/.resume/` (an interrupted run starts over) |
| `--fresh` | off | remove this configuration's cache first: every scene is computed again |
| `--keep-cache` | off | keep the scenes' results after their split is written |
| `--drop-cache` | off | remove the scenes' results of every written split, also those kept for failed scenes or by `--keep-cache` |
| `--retries N` | `2` | a scene whose worker died (segfault, OOM kill) or timed out is tried again, alone, N times |
| `--scene-timeout S` | none | kill a worker after S seconds on one scene (then retried) |
| `--max-crashes N` | `10` | stop the run (exit 3) when N scenes crashed on every attempt; `0`: never |
| `--skip-scenes ID\|FILE ...` | none | leave these scenes out: ids, or files with one id per line (`#` comments; AFMN's `known_crash_scenes.txt` format). An id that is no scene of the release (scene table) nor of the copy is an error (exit 2: a typo or a prefix); ids of other splits or not in this copy are fine (a curated list of the full release). Nothing left to convert in a split: exit 2 |
| `--skip-failed` | off | leave out the scenes in `OUT/failed_scenes.txt` (the failures of earlier runs) |

## Long runs: resuming, crashes, memory

**Resume (default on).** Each scene's result (its summary and record) is cached under
`OUT/.resume/<key>/scenes/<split>/<scene>.pkl` as it finishes (the split is written from these files), and each written split under `OUT/.resume/<key>/splits/<split>.pkl` (its scenes, failed scenes, files,
stats and per-scene summaries), the city GT under `city/<City>.json`; every file is written to a temporary name and
renamed. An interrupted run (Ctrl-C, `kill -9`, a crash of the main process, the machine) continues with **the same
command**: a split is not redone if it has the same scenes and the same `labels_provenance` (below) and **every one of its
files still has the size and SHA-256 recorded when it was written** (a run with other options that writes the same
file names, e.g. `--centerline` or the `mapqr` and `sdtagnet` profiles, makes the next run redo the split; AFMN's
infos, shared by both groupings: the label set's `labels_id` there and the same samples); the cached scenes of the
other splits are not computed again (while their data fingerprint is unchanged), the rest is. The files are byte-identical to an uninterrupted run's (tested: killed
mid-split and after the first split, benchmark and AFMN layouts); `manifest.json` differs only in `timing` and
`run`. `<key>` hashes everything a scene's result depends on: the options except `--workers`, `--splits`,
`--split-definition`, `--scenes` and `--include-*`, the dataset root and its release manifest, the split
definition's name and id, the versions and source code of this
package and of the kitscenes API, the lanelet2, numpy and Python versions (`key.json` lists them); and **each
scene's data fingerprint** (size and mtime_ns of `timestamp.reference.txt`, `poses.txt`, `calibration/calib.json`,
`calibration/image_corrections.json`, `maps/map.osm`, `maps/origin.json`, `gnss_ins/imu.parquet` /
`gnss_ins.zip`, `index.parquet`) is stored with its cached result: a scene whose data was replaced in place
(a fix of the poses, the calibration or the map at the same path) is computed again, also on copies without a
release manifest. The city GT is reused only with the same scenes, the same city map file (size, mtime) and
`labels_provenance`, and when its file is unchanged. Other options
or versions use another key (the old cache is left alone and named in the log; delete `OUT/.resume/` by hand when
done with it). A scene's result is removed once its split is written with every scene (kept while the split has
failed scenes, so that a rerun only computes those; `--keep-cache` keeps all, `--drop-cache` removes them in any
case); what stays is small (the split entries). The cache of a split takes about what its files take until then (on a small release subset per frame: benchmark
4 kB, mapqr 24 kB, afmn 75 kB; the full train split in profile afmn: about 16 GB). `--fresh` recomputes everything;
`--no-resume` neither reads nor writes the cache. `labels_provenance` covers every scene the command asks for, so a run with
another set of splits or scenes (`--splits train`, then `--splits train val`) redoes every split (one id per
conversion; its scenes come from the cache only while `--keep-cache` kept them).

**Crash supervisor.** The scenes run in `--workers` worker processes. A worker that dies (a segfault in lanelet2's
native code, a kill by the OOM killer, any exit) or runs past `--scene-timeout` does not stop the run: it is
replaced, and its scene is tried again **alone** (no other scene next to it, so it has the memory of all workers),
up to `--retries` times. A scene that crashes on every attempt is **failed**: left out of its split's files (the
split is written without it), recorded in `manifest.json` (`failed_scenes`, and `run.crashes` with the reason of
every attempt, e.g. `killed by SIGSEGV (segmentation fault)`, `killed by SIGKILL (out of memory, or killed by
hand)`, `timed out after 600 s`) and in `OUT/failed_scenes.txt` (`<scene>  # <split>: <reason>`). A Python error in
a scene is failed at once (it is deterministic). The run ends with a summary (scenes computed and reused, scenes
that crashed and succeeded on a retry, excluded and failed scenes, the samples per split; layout `afmn` also at AFMN's
`interval=5`; AFMN derives its schedule from its train dataset) and **exit code 1 if a scene failed** (2: wrong
options, an unknown `--scenes` / `--skip-scenes` id, a requested split without scenes or with every scene
excluded, a lanelet2 below 1.2.3+kitscenes3 or the wrong build for the label recipe; nothing is written then;
3: `--max-crashes` reached or a worker could not start, 130: interrupted). Then:

- the same command retries the failed scenes (the others come from the cache) and rewrites their splits;
- `--skip-failed` leaves the scenes of `failed_scenes.txt` out (listed under `run.excluded_scenes`, exit 0): the
  split as written stays;
- `--skip-scenes FILE` leaves out a curated list (e.g. AFMN's `environment/jobs/known_crash_scenes.txt`).

`--max-crashes` (10, AFMN's limit) stops the run when that many scenes crashed on every attempt: then it is
no longer one bad scene (too little memory, a broken lanelet2 build); the finished scenes are cached. A worker
that dies before it is ready (an import error) stops the run at once (not a scene's fault). Workers die with the
main process (Linux `PR_SET_PDEATHSIG`), also on `kill -9`.

**Memory.** Per worker: one scene (its lanelet2 map, converter and the frames' GT); peak RSS on a small release subset 140 MB
(benchmark), 160 MB (mapqr), 215 MB (afmn) per worker (`manifest.json`: `run.max_rss_mb`). The main process keeps a
summary per scene; a finished scene goes to the resume cache at once and each split is assembled from the cached
scene files, one scene at a time. How much of a split is in memory then depends on the format:

- layout `afmn` (label caches per scene, infos without GT) and the kitscenes-map-eval JSON: one scene at a time; only
  the infos' samples (no GT) grow with the split;
- the MapTRv2 and the stream infos are one pickled object per split: their samples with the GT of the whole split
  are in memory while the file is written (the pickler also copies each array's bytes once).

Measured on a small release subset (heap of the main process, `tracemalloc`; train split, 1 / 3 scenes): afmn
45 / 71 MB (bounded: the largest scene about three times), mapqr 25 / 60 MB, benchmark 26 MB. For the train split
of the full release (about 1,200 scenes, 215k frames) that is about 4-5 GB of heap in profile afmn (the infos'
samples without GT, 18 kB each with their camera arrays, plus one scene); profile mapqr (sdtagnet similar) about
22 GB for its MapTRv2 infos (about 19 MB per scene of 190 frames). Without the cache (`--no-resume`) the records of
the split being computed stay in memory. On shared machines run it in its own memory-limited scope, so
that the kernel's OOM killer hits only the run and not the session (systemd-oomd kills a whole session scope under
memory pressure): a worker killed there is retried; the main process killed there leaves the cache, and the same
command resumes (with a higher limit):

```bash
systemd-run --user --scope -p MemoryMax=16G -- \
  kitscenes-map-converter $KITSCENES_ROOT ./datasets/kitscenes --profile afmn --infos-suffix _3d --workers 6
systemd-run --user --scope -p MemoryMax=48G -- \
  kitscenes-map-converter $KITSCENES_ROOT ./gen_labels --profile mapqr --workers 6
# interrupted or killed: the same command continues
```

## Profiles

A profile is a named preset of the options above (`config.PROFILES`; options given on the command line win). The
one place where a project's own conventions live: its port keeps only a config that names the profile.

| Profile | Options | For |
| --- | --- | --- |
| `benchmark` (default) | road frame, `maptr` grouping (divider, ped_crossing, boundary), crosswalk polygons, exact crop to 60 x 30 m, 20 points, `max_height_diff 4`, scene chaining | the benchmark GT and all projects that train on it |
| `mapqr` | `--frame base --grouping default --crosswalks lines --max-height-diff 0 --chaining frame --no-city-gt --prefix ll2_custom` | MapQR / MapTRv2 KITScenes port: its 54-class configs, traffic-element edges (GNN head), base-frame `point_cloud_range` |
| `sdtagnet` | `mapqr` + `--sampling vertices --sd-prior sdtagnet --sd-snapshot scene --sd-road-height-m 2.1` | SDTagNet KITScenes port: its 54-class configs read the map vertices (SDTagNet resamples in its dataset) and the OSM SD prior of each scene's weekly snapshot (correct UTF-8) in the layout of the converter of its paper run (`tools/sdtagnet/custom_ll2_map_converter.py`); **its paper run: `--labels paper-v2.0.0`**, which also sets `--virtual --sd-snapshot paper_2026-05-03` (the 2026-05-03 Overpass files with their double-encoded text, [below](#sd-map-prior-sdtagnet)) and keeps 2.1 m; an explicit other value of these options is refused |
| `afmn` | `--frame base --grouping default --crosswalks lines --max-height-diff 0 --chaining frame --roi 100 50 --sampling fixed60 --te-sampling fixed20 --min-element-length 1e-6 --layout afmn --z-range -5 10 --no-city-gt` | AFMN KITScenes port: the files of the converter of its paper runs (`tools/data_converter/kitscenes_converter.py`); `--grouping default` (its 54 classes) or `maptr_simple` (its 3 classes), `--dims 2` for its 2D label sets, `--infos-suffix _3d` for its 3D infos ([below](#afmn-layout)) |

`--profile mapqr` writes the layout of the converter MapQR's paper models were trained with (`tools/maptrv2/custom_kitscenes_map_converter.py`; defaults:
annotation keys, `_map_data_idx`, TE edges, cameras, `e2g_*`, extrinsics, intrinsics) with the fixed labels of the
kitscenes API. Against that converter's pickles on a small release subset (6 splits with maps, 2,375 frames): duplicate
lines are gone (88,208 -> 86,305 elements, mostly centerline paths that part outside the box); lines are cut exactly
to the box (28,042 elements move, median 2 cm, 99 % within 0.16 m, at most 2.5 m where a cut piece is resampled);
TE edges follow (1,134 frames). Cameras, poses and calibration are identical (that comparison: the default
recipe without the IMU refinement; `--labels paper-v2.0.0` gives that converter's labels, see
[Label recipes](#label-recipes)). The `token` is the same, `<scene>_<frame index:04d>`; `timestamp` is the int below instead of
`"<scene>_<t_ns:012d>"` (same order); the converter's sample fields (`location` instead of `city`, `ego_frame` in
`metadata`) and no `sequence_uuid`, `category_name`, `bag_name` or per-camera `cam_intrinsic` (MapQR reads none of
them). Its `--use-virtual` is `--virtual` here. **Its `--ignore-map-elevation` has no equivalent**: it set the
converter's `ignoreMapElevation` (labels flattened to z = 0, the poses kept at the map's height, e.g. `e2g` z
164.4 m on val/7080aa7f), while `--ignore-map-elevation` here is SDTagNet's option (map and labels flat,
the base frame 2.1 m above them, `e2g` z 2.1 m; median label z -2.15 vs -2.105 m), also with `--profile mapqr`.
`--labels paper-v2.0.0` reproduces the labels of that converter (see [Label recipes](#label-recipes)).

## Conventions (all outputs)

- **Ego frame = the kitscenes road frame** (`--frame road`, default): the vehicle base frame (on the roof, at
  the top lidar) moved down onto the road by `scene.road_height_m` (2.055 m Hesai, 2.040 m Velodyne); x forward, y
  left, z up, the road at z ~ 0, rigid with the vehicle, like the AV2 and nuScenes ego frames.
  `e2g` / `ego2global` = `frame.T_world_road`; camera `extrinsics` = ego -> camera = `camera.T_sensor_base @
  inv(scene.T_road_base)` (OpenCV camera axes); `intrinsics` = `camera.K` at full resolution (3504 x 2272 for
  the ring cameras). Scale K with the image by `kitscenes.decode.scale_intrinsics(K, (sx, sy))` (=
  `Camera.scaled`, pixel centres on integers); the MapTR family multiplies `lidar2img` by `diag(s, s, 1, 1)`
  instead, which leaves out the half-pixel shift ((1 - s) / 2 px, 0.35 px at s = 0.3). `--frame base`:
  `frame.T_world_base`, `camera.T_sensor_base`, GT not lifted. `metadata.ego_frame` names the frame.
- **Cameras**: `kitscenes.CAMERA_RING_NAMES` order (front, front_left, front_right, rear, rear_left,
  rear_right); a model's per-camera embeddings follow the order of `cams`.
- **World frame**: the local UTM frame of the city's `maps/origin.json`; all scenes of a city share it.
- **GT**: `kitscenes.MapLabelSpec.maptr()` (the MapTR preset of the API): `divider` = lane and bike-lane
  markings, `ped_crossing` = crosswalks as closed rings (one per crossing, counter-clockwise, first point ==
  last point) clipped by the box, `boundary` = the drivable-space border (`DrivableArea`), optionally
  `centerline`. The GT of a frame is `MapLabelSpec.labels(frame, frame=...)`, exactly what a kitscenes sample
  holds: cut exactly to the ROI in the ego frame's x-y (open lines cut, pieces under 0.1 m dropped, rings
  clipped and closed again, under 1 m² dropped), resampled to the preset's 20 points after cutting, lifted into
  the road frame (z + road height) with `--frame road`. Every file holds the same GT (the eval JSON rounded to
  0.1 mm).
- **Element keys**: `"ll2:<member ids>:<piece>"`, the API's `MapLabels.line_keys`: the Lanelet2 IDs the
  element was chained from (crosswalk lanelet IDs for crosswalks) and, where the box cuts a chain into
  pieces, its piece in the order along the chain. Unique per sample and class. With scene chaining a scene
  chain's IDs include the elements it continues into outside the box.
- **Tokens and order**: token = `frame.token` = **`<scene_id>_<frame index:04d>`** (the frame index in the scene,
  10 Hz; the token of every info file, eval GT, prediction and submission; nothing may parse it except to split
  off the scene id, `token.rsplit("_", 1)[0]`); samples are
  grouped by scene (scenes sorted by ID within a split) and in time order. `timestamp` = scene ordinal x
  10^10 + microseconds since the scene start: an int that sorts scene-major (MapTRv2 sorts all samples by it)
  and is exact as a float64.
- **Frames**: a frame is exported when every camera has an image and the pose is valid; the manifest lists
  what was left out per scene. With `--drop-empty` (default) the frames without any GT element are left out of
  the info files and the eval GT alike.
- **Ego motion**: the dataset is opened with `use_imu=True` (default recipe): poses refined with the gyro where a
  scene allows it (`scene.ego_motion.source == "imu"`), else the poses alone; `--no-imu` / `paper-v2.0.0`: the poses
  alone. `metadata.ego_motion` counts the scenes of each source per file.

## Label recipes

| | `default` | `paper-v2.0.0` |
| --- | --- | --- |
| ego motion | IMU-refined where the scene allows (`use_imu=True`) | poses only (`use_imu=False`) |
| region cut | exact cut in the label frame (pieces < 0.1 m dropped) | lanelet2 converter's own cut (`exact_cut=False`) |
| lanelet2 build | any from 1.2.3+kitscenes3 on; the pinned one is 1.2.3+kitscenes4 (bike-marking classes) | **must be 1.2.3+kitscenes3** |
| converter profile extras | per profile | sdtagnet: virtual lines on, SD snapshot `paper_2026-05-03`, 2.1 m OSM height (as the paper run) |

`--labels paper-v2.0.0` gives the labels of the converters the paper's models were trained on (MapQR's and
SDTagNet's `tools/*/custom_*_converter.py`, AFMN's `kitscenes_converter.py`): the ego motion from `poses.txt` alone, the elements as the lanelet2 converter cuts them out of its
yaw-only rectangle, and exactly lanelet2 1.2.3+kitscenes3 (the API's `kitscenes.map.check_label_recipe` refuses
another build and prints its install command). Use it to evaluate or fine-tune the published checkpoints on
the labels they were trained with. The `default` recipe is better for new work: IMU-refined poses (the gyro
refines the rotation between the poses), elements cut exactly at the box in the label frame (no slivers, no elements reaching
outside), and, with lanelet2 1.2.3+kitscenes4 (the build `kitscenes[map]` pins), the bicycle lane markings as
classes of their own: `BikeMarkingDashed` / `BikeMarkingSolid` (the `bike_marking_dashed` / `bike_marking_solid` keys
of the converter groupings `default` and `road_border_merged`, which kitscenes3 leaves empty and labels them
`dashed` / `solid`). The benchmark classes (`maptr`: bike markings are `divider` either way) and the `maptr_simple`
and `m3tr` groupings are the same with both builds. Both use the release calibration. `paper-v2.0.0` also scores the paper's frames
(every 4th val sample, [Scored frames](#scored-frames)); its stream infos hold exactly those frames (4 frames
apart within a scene, the phase per scene) with their track ids, and `metadata.exact_cut` is false (kitscenes-map-eval
then clips neither GT nor predictions). **One output folder per recipe:** the converter writes
its usual subfolders (`maptrv2/`, `streammapnet/`, `eval/`, `afmn/`, ...) into the OUT given; the convention is
`<labels_out>` for `default` and `<labels_out>_paper-v2.0.0` for `paper-v2.0.0` (e.g. `gen_labels/maptrv2/` and
`gen_labels_paper-v2.0.0/maptrv2/`); the ports' `label_recipe` setting selects the folder and refuses infos whose
`metadata.label_recipe` differs. A run into an OUT whose `manifest.json` names the other recipe prints a warning
and redoes every split. The recipe is recorded in every
file (`metadata.label_recipe`), its labels differ (`labels_id`), and kitscenes-map-eval refuses a submission made with the other one.

Checked on a small release subset, each of those converters in a Python 3.9 environment with lanelet2
1.2.3+kitscenes3, against `--labels paper-v2.0.0` (Python 3.9, the same lanelet2), every field but the tokens
compared:

| Converter | Profile | Result |
| --- | --- | --- |
| MapQR `tools/maptrv2/custom_kitscenes_map_converter.py` | `mapqr`, the 6 splits with maps (2,375 frames, 86,324 elements) | same samples and order, every key, `_map_data_idx` and edge; poses and calibration identical; points within 9.6e-8 m |
| SDTagNet `tools/sdtagnet/custom_ll2_map_converter.py` (the paper run) | `sdtagnet` (train + val, 890 frames, 56,606 elements incl. `virtual`) | the same, and the 11 OSM keys of every frame; points within 3e-11 m (an empty node array is (0, 3) here, (0,) there) |
| AFMN `tools/data_converter/kitscenes_converter.py`, 3D, both groupings | `afmn --keep-empty --infos-suffix _3d` | every label cache (66,000 arrays) and the infos identical (max difference 0); `te_ts_crossbuck` (taxonomy v3 here) has no element in that subset |

## Test infos without labels

`--splits ... test` (and `map_change_test`, with `--include-map-change` or by name) writes the same info files
for the test splits, which ship no maps: every frame with every camera and a pose (no drop-empty without labels),
with every non-GT field of the other splits (images by reference, poses, `can_bus`, calibration, tokens,
`prev`/`next`, `location`, `map_changed`) and **empty GT**: every class key with an empty list (benchmark:
`annotation` and `annotation_keys` `{class: []}`; converter groupings: every key, `<key>_map_data_idx` and the
edge lists empty; stream infos: `annotation_track_ids` empty, a tracks file without tracks; AFMN: label caches
with empty frames). **The SD prior is kept** (`--profile sdtagnet`: the 11 `osm_map_*` keys per frame exactly as
for train and val, from the same snapshot: weekly by default, `paper_2026-05-03` with `--labels paper-v2.0.0`;
the API places a test scene with its city's origin). `metadata.has_labels` is `False` and `metadata.drop_empty`
`False`; **no eval GT** (the benchmark's GT of the test splits is not published) and no city GT. `test-e2e` is
not a map split (kitscenes-e2e). `--masked-elements` (the HD map as a prior) is refused with a test split.

## Scored frames

One common set of scored frames for every model. Every info file's `metadata` (all splits, test infos too) and the
eval GT's `meta` carry:

| Key | |
| --- | --- |
| `eval_frames` | the rule: default `{"rule": "scene_index_mod", "interval": 4}`: per scene the frames whose frame index is divisible by 4, **2.5 Hz** (KITScenes is 10 Hz like AV2, where MapTracker uses interval 4); the same frames as the stream infos (`config.SCORED_INTERVAL`, the one constant for both). `paper-v2.0.0`: `{"rule": "list_stride", "interval": 4}`: every 4th sample of the split's info list in its order (the MapTR family's `load_interval=4`; the paper: "evaluated on every fourth frame of the val split", 13,123 frames on the full release, i.e. a val list of 52,489-52,492 frames) |
| `eval_tokens` | the ordered tokens that are scored (with drop-empty only kept frames, so a frame without GT is never scored); the eval GT has exactly these samples |
| `frames_id` | 16 hex of SHA-256 over the ordered `eval_tokens` and the label semantics (no GT, no `has_labels` / `drop_empty`: the tokens are the selection) |

Ports evaluate and submit on `eval_tokens` (not their own `load_interval` / `interval` for val and test; training
is unchanged; predicting more frames is allowed) and copy `frames_id`, `labels_id`, `label_recipe` and
`has_labels` into the submission's `meta`. The test infos score every frame by the rule (no labels, nothing
dropped): **a hidden test GT is converted with `--keep-empty`**, then it has the same tokens and `frames_id` and
scores submissions made from the test infos (tested by simulating one on val). A frame whose labels the
converter fails on (a lanelet2 error for that pose) would be missing from such a GT and change its `frames_id`.

## Label provenance

Every info file's `metadata` (MapTRv2, stream and AFMN infos) and the eval GT's `meta` carry:

| Key | |
| --- | --- |
| `label_recipe` | `default` or `paper-v2.0.0` |
| `use_imu` | whether the dataset was opened with `use_imu` |
| `split_definition` | `{"name", "id"}` of the split definition (`--split-definition`; default `v2.0.0_default_geosplit`); `id` is a hash of its content. kitscenes-map-eval refuses a submission made for another `id` |
| `ego_motion` | `{"imu": n, "poses": n, "none": n}`: the scenes of the file per ego-motion source (`scene.ego_motion.source`) |
| `lanelet2` | the lanelet2 build (e.g. `1.2.3+kitscenes4`; `1.2.3+kitscenes3` with `paper-v2.0.0`) |
| `kitscenes_api` | the kitscenes API's version from its source (`kitscenes.__version__`) |
| `num_samples` | the number of samples of the file (ports size their schedules with it) |
| `drop_empty` | whether frames without GT were left out (False in test infos) |
| `has_labels` | False in the label-free test infos |
| `eval_frames`, `eval_tokens`, `frames_id` | the scored frames, [above](#scored-frames) |
| `labels_id` | **a content hash of the split's labels** (16 hex characters of SHA-256, `labelhash.py`): the ordered tokens of the infos' frames and per frame every GT element as written (class, points rounded to 0.1 mm, element keys / `_map_data_idx`, traffic-element edges, lane segments, masks; the MapTR classes also the track ids of the eval GT's and stream infos' frames), plus the label semantics (classes, roi, ego frame, dims, crosswalks, grouping, sampling, drop_empty, stream and eval interval). No camera matrices, poses, images, SD prior, versions, paths or file times: the same labels give the same id in any environment (checked: Python 3.9 / numpy 1.23 in a Docker image and Python 3.12 / numpy 2.5 on the host give the same ids for the benchmark and mapqr profiles, with different `labels_provenance`), any label change a new one. Test infos: the tokens and semantics. **The info files and the eval GT of one split carry the same id**; kitscenes-map-eval refuses a submission with another one. Points are rounded to 0.1 mm, not finer: two environments differ by float noise (up to 2e-6 m), which flips a 1 µm rounding in a few elements per scene; a coordinate within the noise of a 0.1 mm boundary can still flip it (rare) |
| `labels_provenance` | a digest of what the conversion's labels and frames can depend on, known before converting: the options that affect them, the code versions (this package and the API with their source, lanelet2, numpy, Python) and the data fingerprint of every scene the command asks for (its splits and `--scenes`, before `--skip-scenes` / `--skip-failed`). One per conversion (also in `manifest.json` and the city GT's `meta_info`); it keys the reuse of written splits (resume). It changes with the environment; `labels_id` does not |

The AFMN infos also list `label_sets` (label set -> its split's `labels_id`): a second grouping written into the
same file keeps the other's entry, and `metadata.labels_id` is the last run's; each label set's `manifest.json`
has `labels_id` and `labels_provenance` per split. `manifest.json` has `labels_id` per split and `labels_provenance`.

## Output formats

### MapTRv2 AV2-offline infos (`maptrv2/*.pkl`)

`{"samples": [...], "metadata": {...}}`, every frame (10 Hz; MapTRv2 subsamples with `load_interval`). A
sample has the fields of MapTRv2's `tools/maptrv2/custom_av2_map_converter.py`

```
token, log_id (= scene id), timestamp (int, see above), lidar_path (""), e2g_translation (3,), e2g_rotation (3, 3),
cams{camera: {intrinsics (3, 3), extrinsics (4, 4, ego -> camera), e2g_translation, e2g_rotation}},
annotation{divider, ped_crossing, boundary[, centerline]: [(N, 3) float32]}
```

plus the image reference `split` (the scene's release folder, e.g. `map_change_train` in a train file with
`--include-map-change`, or `val` in the train file of a split definition that moves it), `scene_id`, `frame_idx`, and `width`, `height` per camera; `scene_name`, `scene_token`,
`sample_idx`, `t_ns`, `prev`/`next` (tokens, `""` at the scene ends), `location` (city), `map_changed`,
`ego2global` (4, 4), `can_bus` (18: nuScenes layout from `scene.ego()`: position, quaternion w x y z,
acceleration, angular velocity, velocity, yaw rad and deg; MapTRv2 recomputes its own) and `annotation_keys` (the
element keys, index-aligned with `annotation`). MapTRv2's own converter has `img_fpath` per camera; here the
project's dataset class turns the reference into its loader's input (see [Training](#training-reading-the-images)).
**Metadata** (`metadata`, both info formats; data only): `format`, `format_version` (3), `split_definition` (`{name, id}`),
`kitscenes_api`, `dataset_manifest_sha256` (SHA-256 of the root's `data/sequence_archives.csv` when the copy has
it, else None), `split`, `classes`, `grouping`, `crosswalks`, `roi`, `dims`, `ego_frame`, `cameras`, `chaining`,
`sampling`, `max_height_diff`, `frame_step`, `versions`, `interval`, and the label provenance
([below](#label-provenance): `label_recipe`, `use_imu`, `ego_motion`, `lanelet2`, `num_samples`, `drop_empty`,
`has_labels`, `labels_id`, `labels_provenance`).

### Converter groupings: MapQR's layout

With `--grouping default|m3tr|road_border_merged` (profile `mapqr`) only the MapTRv2 infos are written, and
`annotation` has one key per line type of the grouping (`Virtual` left out) and per traffic element type, in
snake case (`road_border`, `dashed`, `centerline`, `te_stop_line`, `te_tl_car`, `te_symbol30`, ...): lists of
(20, 3) float64 arrays, `<key>_map_data_idx` (the converter's row of each), `te_to_te_edges` `(src_key, src_idx,
tgt_key, tgt_idx)` and `te_to_centerline_edges` `(te_key, te_idx, centerline_idx)` (indices into the lists). The
elements are the converter's, in its region (the yaw-only ground-plane rectangle, no exact crop), elements under
5 cm dropped (an edge to a dropped piece goes to another piece of the same element), resampled to 20 points.

### SD-map prior (SDTagNet)

The SD maps are read through the kitscenes API (`kitscenes.sdmap`).

**Snapshots.** By default (`--sd-snapshot scene`) each scene gets the release's snapshot of its city and recording
week (`openstreetmap_sd_maps/<City>_<YYYY>-W<ww>.osm.pbf`, the scene table's `sd_snapshot`), through the public API
(`scene.sd_map`; with `--sd-maps DIR`, `scene.load_sd_map(DIR/<file>)`). **For reproducing the SDTagNet
paper run:** `--sd-snapshot paper_2026-05-03 --sd-maps <release>/openstreetmap_sd_maps` takes the 2026-05-03
Overpass files that run used (`paper_2026-05-03/<City>.osm`, in every download), with their
double-encoded text as SDTagNet's converter read it.
On a small release subset (train + val, 890 frames) the two differ: val (Frankfurt 2025-W34, Karlsruhe 2026-W12) has the same
elements and geometry; train's Karlsruhe 2026-W06 scene has fewer elements than the 2026-05-03 files (train: nodes
6,584 vs 8,690, way pieces 11,380 vs 12,492, relations 490 vs 492; per frame the ways lie a median 4 mm apart, 90th
percentile 0.37 m); the tag text differs (the weekly files are correct UTF-8: 0 vs 3,156 double-encoded strings;
11,958 of 16,702 way-tag strings equal). 190 of 890 frames are identical in all 11 keys. Both weekly paths
(`scene.sd_map`, `--sd-maps`) give identical files.
`--sd-prior sdtagnet` (profile `sdtagnet`) adds to every sample's `annotation` in the MapTRv2 infos the 11 keys of
SDTagNet's KITScenes converter (`kitscenes_map_converter.sdtagnet.to_sdtagnet(scene.sd_map, frame.pose, roi)`, a
re-implementation of that converter's shapely patch query on the API's SD map): `osm_map_nodes_pts` ((N, 3) float64), `osm_map_nodes_tags`,
`osm_map_ways_pts` (list of (k, 3) float64 arrays: the way pieces inside the ROI rectangle, turned with the pose's yaw),
`osm_map_ways_tags`, `osm_map_relations_tags`, `osm_map_relations_{node,way,relation}_member_indices` and
`_member_tags` (tags as text `"k: v, k2: v2, "`). Points are in the ego frame, the SD map put `--sd-road-height-m`
below the base origin (lifted with the labels in `--frame road`). Ways are arrays, not shapely LineStrings as in that
converter's pickles, so the files do not depend on the shapely version (SDTagNet's dataset turns them into
LineStrings). `metadata.sd_prior` names the snapshot and options; the manifest's `stats.<split>.sd_prior` lists the
snapshots used and the frames per scene without any SD element (outside the snapshot's area; v2.0.0 train with the
2026-05-03 snapshots: 239 frames in 3 Sindelfingen scenes). OpenStreetMap data, © OpenStreetMap contributors, ODbL 1.0:
the info files with the prior fall under the ODbL.

Against SDTagNet's own converter (the code of its 60 x 30 m paper run) on a small release subset (train + val,
5 scenes, 890 frames, same data): `--labels paper-v2.0.0` gives its labels and OSM keys (see
[Label recipes](#label-recipes)). With the default recipe and `--sd-snapshot paper_2026-05-03` the OSM keys are
identical in every frame (points to 1e-10 m, all tag texts and member indices); the labels differ at the ROI
border (the API's exact cut: 12,000 of 20,300 train / 5,900 of 9,600 val elements identical, the others move at
most 5.4 cm on average, every differing vertex within 0.5 m of the border; measured without the IMU refinement),
slivers under 5 cm are dropped, and `virtual` is left out unless `--virtual`. Also different from that
converter: `frame_idx` instead of `frame_index`, `timestamp` scene-major (see Conventions) instead of ns since the
scene start, `location` instead of `city`. Its other options are general options here: `--masked-elements`,
`--virtual` (its `--use-virtual`, on by default there), `--ignore-map-elevation`, `--grouping maptr_simple` (its
`--type-grouping maptr_simple`); see [SDTagNet's converter options](#sdtagnets-converter-options).

### HD-map masking (M3TR)

`--masked-elements` (converter groupings, MapTRv2 infos) writes M3TR's HD-map masks as SDTagNet's KITScenes converter
does: per sample and annotation key `<key>_masked_indices` (int64 positions in `annotation[key]`) and `<key>_masked`
(bool, one per element; masked = to be completed by the model, unmasked = the HD prior), and `masked_elements` (the
variant's spec). The first entry selects the mode:

- `all`: every element (lines and traffic elements);
- `ego_lane`: the line elements chained from a lanelet of the compound centerlines through the ego lanelet (matched
  at the pose with `lanelet2.matching`, 3 m) in the converter's map data;
- `ego_road`: the same for every lanelet of the ego road (left / right neighbours and adjacent lanelets in the
  vehicle routing graph, Germany) and the road of each lanelet on those paths;
- `random`: one of the converter's 7 presets (`masking.RANDOM_MASKING_LIST`) per frame, seeded by the frame token
  (SDTagNet's converter draws it unseeded); `random_whole_dataset`: one sample per preset, in that order (7 samples
  per frame, same token);
- otherwise converter type names (`Solid`, `TSStop`) or keys (`solid`, `te_ts_stop`), each masked as a whole.

Elements are tied to lanelets through the converter's compound line strings (`pointMatrixCpdLineStrings(type,
row).features[*].laneletIDs`), the API's labels matched to the converter's rows by their member ids; traffic
elements are masked only by `all` and by type. Without `--masked-elements` there are no mask keys (SDTagNet's dataset
then treats every element as masked: no HD prior).

### AFMN layout

`--layout afmn` (profile `afmn`) writes the files of AFMN's `tools/data_converter/kitscenes_converter.py`:

- `afmn/kitscenes_map_infos_<split><suffix>.pkl`: `{"samples", "id2map"}`; a sample per frame with every camera and a
  pose (`token`, `scene_id`, `frame_idx`, `scene_name`, `sample_idx`, `prev` / `next` (-1 at the scene ends),
  `e2g_translation`, `e2g_rotation`, `cams{camera: {intrinsics, extrinsics}}`; images by reference); `id2map[scene]
  [label_set]` = `labels/<label_set>/<scene>.pkl`. A second run with the other grouping into the same folder adds its
  label set (AFMN converts `maptr_simple` and `default` into one file).
- `afmn/labels/<grouping>_<L>x<W>[_3d_v1]/<scene>.pkl` and `manifest.json`: per frame AFMN's classes with 60 points per
  line and 20 per traffic element, `_instance_ids` (the element's index among the API's labels of its type),
  `_te_edges` `(src_class, src_index, tgt_class, tgt_index)` between kept elements and `_sentinel_dropped`; 3D caches
  name `coord_dim`, `coordinate_frame` "ego", `geometry_version` "3d_v1" and `z_range`; the manifest has AFMN's z
  statistics (`observed_z_range`, `z_out_of_range_count`, `scene_geometry_stats`) and `converter_settings` (frame,
  ROI, sampling, chaining, height filter, ...). **A run refuses to write into a label set made with other settings**
  (exit 2: point counts, `max_height_diff`, `coord_dim`, `geometry_version`, `z_range`,
  every `converter_settings` entry, and for `--grouping default` the taxonomy version;
  the label set's name only says grouping and
  size); `--fresh` replaces it (removes its manifest and the scene files it lists). `--max-frames` is not checked
  (a test option).
- Classes (AFMN's taxonomy v3): `--grouping default`: the keys without `virtual`, `unknown`, `te_unknown`,
  `te_ts_misc` (54 classes); `--grouping maptr_simple`: `divider`, `boundary` (the grouping's
  `RoadBorder`, which chains road borders, curbstones and fences) and `ped_crossing`, no traffic elements, no edges.

```bash
for g in maptr_simple default; do
  kitscenes-map-converter $ROOT ./datasets/kitscenes --profile afmn --grouping $g --infos-suffix _3d   # AFMN's 3D runs
done
```

Against AFMN's own converter on a small release subset (train + val, 890 frames), both in
the SDTagNet training image (Python 3.9, lanelet2 1.2.3+kitscenes3 cp39), 3D (`--infos-suffix _3d`) and 2D
(`--dims 2`), both label sets: the same samples, poses, cameras, `id2map` paths and label frames; every element
identical (3D train 33,473 + 11,620, val 15,313 + 5,580; 2D train 33,477 + 11,623, val 15,314 + 5,580), every
`_instance_ids` list and every edge identical (3D 7,816 + 2,889, 2D 7,814 + 2,889), the manifests' z statistics
equal. Differs: `token` is `frame.token` (`<scene>_<frame index:04d>`, the shared convention) instead of
`<scene>_<frame idx:09d>`; no `img_fpath` (images are read by reference); label caches only for the frames of the infos (AFMN's had
every frame with a pose; in that subset the same); the manifest has `producer`. With the cp312 build of lanelet2
(Python 3.12) a few train elements and edges come out differently (3D: 7 of 7,816 edges missing, 2 extra; 2D: 5 of
45,100 elements and 7 edges missing); val is identical.

### SDTagNet's converter options

Each option of SDTagNet's `tools/sdtagnet/custom_ll2_map_converter.py` is a general option for every
converter grouping and profile. Checked against that converter on a small release subset (train + val, 5 scenes, 890 frames;
`--profile sdtagnet --roi -30 -15 -5 30 15 10`, elements matched by identity, else the nearest within 1 m):

| SDTagNet option | Here | Result on that subset |
| --- | --- | --- |
| `--masked-elements all` / `ego_lane` / `ego_road` / `Solid Dashed TSStop` | `--masked-elements ...` | same samples; the mask of every matched element agrees (all four modes: 27,646 train + 11,138 val elements each); masked counts differ only by the 8 slivers this converter drops; `_masked_indices` = positions of `_masked` in both |
| `--masked-elements random_whole_dataset` | the same | 3,990 + 2,240 samples (7 per frame, same order); masks agree on all 193,522 + 77,966 matched elements |
| `--masked-elements random` | the same | one preset per frame, seeded by the token (SDTagNet's draw is unseeded, so not comparable sample by sample) |
| `--ignore-map-elevation` | `--ignore-map-elevation` (`--flat-base-height-m 2.1`) | poses identical (`e2g` z = 2.1); OSM prior identical in every frame; labels 38,774 -> 38,771 elements, 36,245 identical, the others within 5.9 cm (mean distance; the exact cut at the box) |
| `--type-grouping maptr_simple` | `--grouping maptr_simple` | same keys; 36,275 -> 36,267 elements, 23,568 identical, the others within 6.6 cm (the exact cut) |
| `--use-virtual` (its default) | `--virtual` | `virtual`: 3,628 -> 3,627 elements, 2,813 identical, the others within 6.6 cm |

The remaining differences are the fixed labels of the kitscenes API (lines cut exactly at the box; slivers under
5 cm dropped, `--min-element-length`), as for the labels themselves ([SD-map prior](#sd-map-prior-sdtagnet)).

### StreamMapNet-style infos (`streammapnet/*.pkl`)

The same sample dicts, every `stream_interval`-th frame per scene (so a project uses `interval=1`; StreamMapNet's
`samples[::interval]` on the concatenated list would mix scenes), with `prev`/`next` as tokens or `-1` at the
scene ends (StreamMapNet starts a sequence at `prev == -1`), `lidar_fpath` (`""`), `sample_idx` = the position
in this file, and `annotation_track_ids` (the track of each element, see below).

### MapTracker tracks (`*_gt_tracks.pkl`)

MapTracker's format (`tools/tracking/prepare_gt_tracks.py`), next to the stream infos where MapTracker looks
(`ann_file[:-4] + "_gt_tracks.pkl"`):

```
{scene_name: {"sample_ids": [index into samples, ...],
              "instance_ids": [{label: {local index: track id}} per sample]}}
```

labels are MapTracker's `cat2id` (`ped_crossing` 0, `divider` 1, `boundary` 2; `centerline` 3), the local
index is the element's position in `sample["annotation"][class]`, track IDs are dense ints per scene and
class in order of first appearance. The dataset class must keep every element in this order (MapTracker's
`VectorizeMap` does, as long as the elements are passed as LineStrings, closed crosswalks included).

**ID-based tracks, and how they differ from MapTracker's.** MapTracker builds its GT tracks by
matching the GT of consecutive frames per class by the IoU of the rasterised polylines, the previous frame
warped into the current one (Hungarian, IoU > 0.01). A GT element gets a new track whenever that overlap
breaks: when it leaves the box and comes back later, or when its shape in the box changes a lot between
frames. The IDs follow visual overlap from frame to frame.

Here the identity is the map element itself. The track key is the element key, (class, Lanelet2 member IDs
of the chain built once per scene, piece); pieces of one chain cut apart by the box are matched over time by
the Chamfer distance in the world frame (Hungarian among the tracks with the same member IDs; with
`--chaining frame`, among tracks sharing member IDs, more shared IDs first). Tracks are never closed: an
element that leaves the box and comes back keeps its ID, also over long gaps, through partial visibility and
shape changes. A prediction must therefore keep one ID over gaps to count as consistent in C-mAP, where
MapTracker's GT would have started a new track: **stricter**. On 4 scenes the two agree for 98.8 %
of the GT lines (1,930 of 1,954); the differences are exactly those re-entries and strong shape changes.
Results are therefore not directly comparable to MapTracker's published nuScenes/AV2 C-mAP; state the
protocol ("KITScenes ID-based tracks") with every number. Also: MapTracker's `prepare_pred_tracks.py` builds
`label * 100 + id`, which collides for scenes with more than 100 tracks of a class (`metadata.tracks` gives
the maximum of the GT tracks); use a larger factor in the project glue.

### kitscenes-map-eval GT (`eval/*.json`)

The `kitscenes-map-eval/map-gt` document, version 1: `meta` (`classes`, `roi` = the crop box, `dims`,
`ego_frame: "road"`, split, versions, ...), `samples` (token -> class -> `[{"points", "key", "track"}]`) and
`scenes` (scene -> tokens in time order) and `road_height_m` (scene -> `scene.road_height_m`). `key` is the
element key, `track` the element's ID-based track over the frames of this file (for temporal metrics). The points
are in the ego frame of the infos (`meta.ego_frame`, `road` by default). **Its frames are those of the info
files**: exactly the split's scored frames, `meta.eval_tokens` ([Scored frames](#scored-frames)); `track` is
computed on those frames, so by default it is the stream infos' `annotation_track_ids` (the stream infos as
predictions score mAP = C-mAP = 1, tested). `meta` has the label provenance (`frames_id`, `labels_id`, the same as
the split's info files, `labels_provenance`, `label_recipe`, `num_samples`, ...; it comes after `samples` in the
file). kitscenes-map-eval refuses a submission whose `frames_id` / `label_recipe` / `split_definition.id` differ, or whose
`labels_id` differs when it was made from labelled infos, and ignores predictions for tokens that are not scored. Test splits: no eval GT. Predictions in the base frame are
evaluated by stating `"meta": {"ego_frame": "base"}` (or `kitscenes-map-eval --pred-frame base`): kitscenes-map-eval
converts them with `road_height_m`, and stops with an error if a 3D submission's z is about one road height off. Evaluating the file against itself gives AP = 1 for every class (tested).

### GlobalMapNet city GT (`globalmapnet/<City>_gt.json`)

GlobalMapNet's global-map JSON (`map_utils/nusc_gt_map.py`), one per city, keyed by the samples' `location`:

```
{"meta_info": {"map_name": City, "location": City, ...}, "poses": [],
 "map_elements": [{"category": "road" | "lane" | "ped", "coords": [[x, y], ...],
                   "details": {"score": 1.0, "global_id": "KITSKARB00000017", "map_ids": [...], "key": "ll2:...:0"}}]}
```

2D, in the city frame (the frame of the infos' `e2g_*`), from the city map `lanelet2_hd_maps/<City>.osm`: road =
`boundary`, lane = `divider`, ped = `ped_crossing` (closed rings). `global_id` follows GlobalMapNet's
16-character pattern (dataset + city, category, index sorted by centroid x + y), `map_ids` are the Lanelet2
line strings (crosswalk lanelets) of the element. Map_change scenes are not covered (their maps differ from the
city map on purpose).

The converter cannot chain a whole city in one call (its path enumeration grows too fast: a 1.6 km square
needs more than 60 GB), so the city is converted in 400 m tiles around the exported scenes
(`--city-extent full`: the whole map). Each tile gives its chains as ordered member IDs (a chain crossing the
tile comes with all members of the tile's submap); the consecutive member pairs of all tiles form a graph in
which a member keeps the two links most tiles agree on; every path (or loop) is one element, its geometry the
member line strings joined end to end. Checked on a small release subset by cutting the city GT built from each scene's
own map into the scene's frames: crosswalks and most lines match the per-frame GT exactly; differences are at
forks, where a scene chain and the stitched city chain can continue into different branches, and along the
box edges.

## Training: reading the images

The images are read at training time, not by this package: [kitscenes-mmdet3d](https://github.com/KITScenes/kitscenes-mmdet3d) (import `kitscenes_mmdet3d`, Python >= 3.9, needs
the kitscenes API but no lanelet2) reads them in the dataloader workers with `kitscenes.open(data_root,
verify=check_crc)` and `frame.image_bytes(camera)` and decodes them there (`img_decoder="cpu"`, the default), or
optionally on the GPU (NVIDIA DALI or nvJPEG), replaying the image augmentations there with the project's own
conventions (output size rounding, camera-matrix scaling). `kitscenes_mmdet3d.sample_image_refs(sample)` turns a sample of these files into the loader's
`[(scene_id, frame_idx, camera)]`. MapQR's and SDTagNet's KITScenes ports use it (MapQR's `docs/kitscenes.md`,
SDTagNet's README).

## Notes

- **Test regions**: the regions of the test splits are cut out of the maps (scene and city maps). In a small
  share of frames (0.7 % of the map frames touch them, 0.03 % lose more than a quarter of the 60 x 30 m box)
  part of the box has no map, so the GT there can be marginally incomplete. This is not marked in the files.
- **map_change and overlap_train_val** are excluded by default (switches above).
- **Sizes**: about 9 kB per frame in the MapTRv2 infos and in the eval JSON (3 classes, 3D, 20 points), about
  a quarter of that at `--stream-interval 4` in the stream infos. Run time: 4-8 ms of GT per frame with scene
  chaining, about 1-2 s per scene (map, chains, file index) per worker process.
- **Memory**: the main process keeps the GT of the scenes of the split being written (a split is written as soon
  as all its scenes are done; then only a summary per scene stays for the city GT and the manifest), and writes
  the eval JSON one sample at a time. Per
  worker and for full-release runs see [Long runs](#long-runs-resuming-crashes-memory).
- **manifest.json** records the run (config, `dataset_root` and output paths, timing); the pickles and the
  GT JSON hold no paths.
- **numpy 1**: the pickles refer only to `numpy.ndarray` and `numpy.dtype` (arrays as raw bytes) and to
  Python built-ins, pickle protocol 4, so they load under numpy 1.x (tested with Python 3.9 + numpy 1.22)
  and numpy 2. Poses, K and extrinsics are float64, GT points float32.

## Development

```bash
pip install -e ".[test]"
pytest            # real-data tests need a KITScenes copy, see tests/conftest.py
KITSCENES_TESTSET=... KITSCENES_TESTSET_ZIP=... KITSCENES_CITY_MAPS=... \
KITSCENES_MAP_CONVERTER_NUMPY1_PYTHON=/path/to/py39-numpy1/bin/python pytest --basetemp=/scratch/pytest
```

## License

Apache-2.0, see `LICENSE`.
