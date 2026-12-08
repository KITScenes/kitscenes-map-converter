"""kitscenes-map-converter: KITScenes info and ground-truth files for vectorized map construction.

Writes, from the kitscenes API, the files the map-construction projects read:
MapTRv2 AV2-format infos (MapTRv2, MapQR, MapTR), StreamMapNet-style infos
(StreamMapNet, MapTracker, GlobalMapNet, HRDX), MapTracker's ``_gt_tracks.pkl``
(ID-based tracks), the kitscenes-map-eval GT JSON and GlobalMapNet's per-city GT.
Only pickles and JSON; a sample names its camera images (split, scene id,
frame index, camera), read in training through the kitscenes API
(kitscenes-mmdet3d), so one file works
for extracted and zipped copies. A project's conventions are a named profile
of the options (``ExportConfig.profile("mapqr")``). See the README.
"""

from kitscenes_map_converter._version import __version__  # noqa: E402

from kitscenes_map_converter.config import PROFILES, RING_CAMERAS, ExportConfig  # noqa: E402
from kitscenes_map_converter.export import RunOptions, export  # noqa: E402

__all__ = ["ExportConfig", "PROFILES", "RING_CAMERAS", "RunOptions", "export", "__version__"]
