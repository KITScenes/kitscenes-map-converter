# Changelog

`kitscenes-map-converter`, the info and ground-truth files of KITScenes for vectorized map construction. It follows
[Semantic Versioning](https://semver.org), like the kitscenes API: before `1.0.0`, a minor release (`0.2` → `0.3`)
may change the interface and a patch release (`0.2.0` → `0.2.1`) fixes bugs, so pin
`kitscenes-map-converter>=0.2.0,<0.3` (or the git tag `v0.2.0`).

## 0.2.0

The first public release, for dataset release **v2.0.0** and the kitscenes API **0.2.0** (`kitscenes[map]>=0.2.0,<0.3`;
the tests use `kitscenes-map-eval>=0.2.0,<0.3`).

- **Outputs**: MapTRv2 "AV2 offline" infos (MapTRv2, MapQR, MapTR), StreamMapNet-style infos (StreamMapNet,
  MapTracker, GlobalMapNet, HRDX), MapTracker GT tracks, the eval GT of kitscenes-map-eval
  (`kitscenes-map-eval/map-gt`), GlobalMapNet city GT, AFMN infos and label caches, and a manifest per run. Only
  pickles and JSON: no images are copied and no paths written; a sample names its images by (split, scene id, frame
  index, camera), so one set of infos serves every copy of the release, extracted, zipped or with downscaled images.
- **Profiles**: a project's conventions (frame, classes, crosswalks, file names) as a named preset of the same
  options (`--profile benchmark|mapqr|sdtagnet|afmn`), so every port reads the same frames, cameras and tokens
  as the benchmark.
- **Label recipes**: `--labels default` (any KITScenes lanelet2 build from `1.2.3+kitscenes3` on; `kitscenes[map]`
  0.2.0 installs `1.2.3+kitscenes4`) and `--labels paper-v2.0.0` (the labels of the v2.0.0 paper runs, exactly
  `1.2.3+kitscenes3`); the converter refuses lanelet2 builds below `1.2.3+kitscenes3`. `--no-imu`, `--frame-step`.
- **Split definitions**: `--split-definition DEF` (a name or a CSV `scene_id,split`) converts another split than the
  default `v2.0.0_default_geosplit` without moving files; the definition is recorded in every info file and eval GT.
- **Test infos without labels**, frames without GT left out by default (`--drop-empty`), **scored frames**
  (`eval_frames`, `eval_tokens`, `frames_id`: every 4th frame index) and **label provenance** (`labels_id`,
  `labels_provenance`), which kitscenes-map-eval checks.
- Camera calibration from `scene.files.rig_original` (the release calibration, also on a copy with downscaled images).
- SD-map prior (SDTagNet) from the release's OpenStreetMap snapshots (`--sd-prior sdtagnet`; the patch query is
  `kitscenes_map_converter.sdtagnet.to_sdtagnet(sd_map, pose, region)`) and HD-map masking (M3TR).
- **Long runs**: resumable (`OUT/.resume/`, keyed by settings, versions and data), with a crash supervisor and
  worker processes; `--fresh` starts over.
