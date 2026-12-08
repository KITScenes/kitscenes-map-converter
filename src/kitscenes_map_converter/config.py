"""Export settings."""

from __future__ import annotations

import dataclasses
import re
from typing import Optional, Tuple, Union

from kitscenes import CAMERA_RING_NAMES

#: The six ring cameras in the order the infos list them (``kitscenes.CAMERA_RING_NAMES``: front, front_left,
#: front_right, rear, rear_left, rear_right; the order the KITScenes checkpoints were trained with).
RING_CAMERAS: Tuple[str, ...] = tuple(CAMERA_RING_NAMES)

#: Class order of the GT (MapTR's label order: divider 0, ped_crossing 1, boundary 2, centerline 3).
MAPTR_CLASS_ORDER: Tuple[str, ...] = ("divider", "ped_crossing", "boundary", "centerline")

#: StreamMapNet / MapTracker / GlobalMapNet label ids (their ``cat2id``); centerline is not one of their classes.
STREAM_CAT2ID = {"ped_crossing": 0, "divider": 1, "boundary": 2, "centerline": 3}

#: GlobalMapNet categories of the city GT.
GLOBALMAPNET_CATEGORY = {"boundary": "road", "divider": "lane", "ped_crossing": "ped"}

#: Points per element: ``fixed<N>`` (N points evenly along the arc length, e.g. the MapTR preset ``fixed20``; any
#: N >= 2), ``adaptive`` (the map's vertices thinned on straights) or ``vertices`` (as mapped).
SAMPLINGS = ("fixed20", "adaptive", "vertices")
_FIXED = re.compile(r"^fixed(\d+)$")


def is_sampling(name: str) -> bool:
    m = _FIXED.match(name or "")
    return name in SAMPLINGS or (m is not None and int(m.group(1)) >= 2)


def sampling_of(name: str):
    """The kitscenes sampling of a :data:`SAMPLINGS` name (``fixed<N>``: ``FixedPoints(N)``)."""
    from kitscenes.map import Adaptive, FixedPoints

    m = _FIXED.match(name)
    if m:
        return FixedPoints(int(m.group(1)))
    return {"adaptive": Adaptive(0.05, 5), "vertices": None}[name]

#: SD-map priors the infos can carry (``ExportConfig.sd_prior``): ``sdtagnet`` = the 11 ``osm_map_*`` annotation
#: keys of SDTagNet's KITScenes converter, from :func:`kitscenes_map_converter.sdtagnet.to_sdtagnet`.
SD_PRIORS = ("sdtagnet",)

#: ``maptr``: the benchmark classes (``MAPTR_CLASS_ORDER``); the others: the converter's line types of that grouping
#: (``Virtual`` only with ``virtual=True``) and every traffic element type, with their edges, as MapQR's annotation
#: layout. ``maptr_simple`` is the converter's MapTR grouping (``getMapTRDefaultSimpleGrouping``, the kitscenes
#: API's ``"maptr"`` grouping: lane markings chained into ``Divider``; ``RoadBorder`` with fences and curbstones) with
#: its raw types as classes, not the benchmark preset.
GROUPINGS = ("maptr", "default", "m3tr", "road_border_merged", "maptr_simple")
#: The kitscenes API's name of each converter grouping.
API_GROUPING = {"default": "default", "m3tr": "m3tr", "road_border_merged": "road_border_merged",
                "maptr_simple": "maptr"}

#: Output layouts of a converter grouping (``ExportConfig.layout``): ``maptrv2`` (MapQR's annotation in the MapTRv2
#: infos) or ``afmn`` (AFMN's infos with ``id2map`` and per-scene label caches, see ``writers/afmn.py``).
LAYOUTS = ("maptrv2", "afmn")

#: M3TR's masking modes (``ExportConfig.masked_elements``, the first entry; otherwise a list of type names / keys).
MASK_MODES = ("all", "ego_lane", "ego_road", "random", "random_whole_dataset")

#: Named presets of the options: a project's conventions (``ExportConfig.profile``, ``--profile``).
PROFILES = {
    "benchmark": {},
    # MapQR / MapTRv2 KITScenes port (the defaults of the converter of its paper models,
    # tools/maptrv2/custom_kitscenes_map_converter.py).
    "mapqr": dict(frame="base", grouping="default", crosswalks="lines", max_height_diff=None, chaining="frame",
                  city_gt=False, prefix="ll2_custom"),
    # SDTagNet KITScenes port (the converter of its paper run, tools/sdtagnet/custom_ll2_map_converter.py): MapQR's
    # layout with the map vertices (SDTagNet resamples in its dataset) and the OpenStreetMap SD prior (OSM 2.1 m
    # below the base origin, as that converter). SD prior: each scene's weekly snapshot of the release (correct
    # UTF-8); the paper run (labels="paper-v2.0.0", RECIPE_EXTRAS) used the 2026-05-03 Overpass snapshots with their
    # text as that converter read it (double-encoded, not repaired) and the Virtual lines.
    "sdtagnet": dict(frame="base", grouping="default", crosswalks="lines", max_height_diff=None, chaining="frame",
                     city_gt=False, prefix="ll2_custom", sampling="vertices", sd_prior="sdtagnet",
                     sd_snapshot="scene", sd_road_height_m=2.1),
    # AFMN KITScenes port (the converter of its paper runs, tools/data_converter/kitscenes_converter.py): base frame,
    # the 100 x 50 m label extent, 60 points per line and 20 per traffic element, every frame, AFMN's infos (id2map)
    # and label caches; --grouping default (its 54 classes) or maptr_simple (its 3 classes).
    "afmn": dict(frame="base", grouping="default", crosswalks="lines", max_height_diff=None, chaining="frame",
                 city_gt=False, prefix="kitscenes", roi=(-50.0, -25.0, 50.0, 25.0),
                 sampling="fixed60", te_sampling="fixed20", min_element_length=1e-6, layout="afmn",
                 z_range=(-5.0, 10.0)),
}

#: The scored frames of the default benchmark: per scene the frames whose index is divisible by this (4: 2.5 Hz).
#: The one place to change it: the defaults of ``ExportConfig.eval_interval`` (the eval GT's ``eval_tokens``) and
#: ``ExportConfig.stream_interval`` (the stream infos, whose track ids are then the eval GT's) are this constant.
SCORED_INTERVAL = 4

#: The label recipes (``ExportConfig.labels``, ``--labels``; the kitscenes API's ``kitscenes.map.LABEL_RECIPES``):
#: ``default`` (IMU-refined ego motion where a scene allows it, the exact cut in the label frame, the pinned
#: lanelet2 build) and ``paper-v2.0.0`` (the labels the paper's models were trained on: poses only, the lanelet2
#: converter's own cut, lanelet2 1.2.3+kitscenes3 exactly).
LABEL_RECIPES = ("default", "paper-v2.0.0")
PAPER_RECIPE = "paper-v2.0.0"

#: What a label recipe sets in a profile besides the labels (``ExportConfig.profile``): the paper run's options.
#: An option given explicitly must agree (else ValueError).
RECIPE_EXTRAS = {
    # SDTagNet's converter had no sliver filter: its paper-run labels keep pieces under 5 cm (3 in 890 frames of
    # train + val)
    ("sdtagnet", PAPER_RECIPE): dict(virtual=True, sd_snapshot="paper_2026-05-03", sd_road_height_m=2.1,
                                     min_element_length=0.0),
}

#: Splits without maps whose label-free test infos the converter writes (every non-GT field, empty GT,
#: ``metadata.has_labels`` False, no eval GT). ``test-e2e`` is not a map split (kitscenes-e2e).
TEST_SPLITS = ("test", "map_change_test")


@dataclasses.dataclass(frozen=True)
class ExportConfig:
    """What to export and how.

    Attributes:
        splits: Output splits: splits of the split definition. The default
            definition's are the release folders (``train``, ``val``,
            ``overlap_train_val``, ...); ``test`` and ``map_change_test`` get
            label-free test infos.
        split_definition: The split definition (``kitscenes.splits.SplitDefinition``:
            its name or a CSV path); None: the default
            (``v2.0.0_default_geosplit``, the release folders). Its splits
            name the output files; a split's scenes are the definition's that
            are on disk.
        include_map_change: Add the ``map_change_`` twin of each split to it
            (flagged ``map_changed``); off by default. Default definition only.
        include_overlap: Also export ``overlap_train_val`` as its own split.
            Default definition only.
        scenes: Only these scene ids (None: all; e.g. a small debug set).
        frame: Ego frame of everything: ``road`` (default; the base frame moved
            down onto the road) or ``base`` (the vehicle base frame on the roof).
        grouping: ``maptr`` (the benchmark classes, cropped exactly to the
            ROI) or a converter grouping (``default``, ``m3tr``,
            ``road_border_merged``): its line types and the traffic elements
            with their edges, in the converter's region (MapQR's layout; only
            the MapTRv2 infos are written).
        crosswalks: ``polygons`` (closed rings, one per crossing) or ``lines``
            (the converter's perimeter lines).
        roi: ``(xmin, ymin, xmax, ymax)`` in the ego frame (x forward, y left);
            default the 60 x 30 m box centred on the vehicle.
        dims: 3 (default) or 2.
        centerline: Add MapTRv2's ``centerline`` class (``maptr`` grouping).
        lane_segments: Add the lane segments (centerlines between branch
            points) and their successor edges to the info files (``maptr``
            grouping).
        sampling: Points per GT element: ``fixed20`` (the MapTR preset: 20
            points), ``adaptive`` (the map's vertices thinned on straights,
            ``Adaptive(0.05, 5)``) or ``vertices`` (as mapped).
        chaining: ``scene`` (chains built once per scene: stable element keys,
            the basis of the tracks; needs the KITScenes build of lanelet2) or ``frame``.
        max_height_diff: The preset's height filter (m), None for none.
        cameras: Cameras per sample (default: the six ring cameras).
        stream_interval: Every n-th frame of a scene in the StreamMapNet-style
            infos and the MapTracker tracks (default ``SCORED_INTERVAL``, 4: 10 Hz -> 2.5 Hz, the scored frames).
        eval_interval: The scored frames (``evalframes``): per scene the frames whose index is divisible by it
            (default ``SCORED_INTERVAL``, 4: 2.5 Hz, the stream infos' frames); the eval GT has exactly those tokens (``eval_tokens``
            in every info file). The paper recipe scores every 4th sample of the info list instead.
        drop_empty: Leave frames without any GT element out of the info files and
            the eval GT (default, every split with labels; MapTracker asserts GT in every
            sample); prev/next then link the kept frames. Test infos (no labels) keep every frame.
        city_gt: Write the GlobalMapNet per-city GT.
        city_extent: ``scenes`` (map around the exported scenes) or ``full`` (the whole city map).
        city_tile_m: Side of the square tiles the city map is converted in.
        workers: Worker processes for the per-scene work (crash-supervised, :mod:`supervisor`); 0: in the main
            process (debugging; a crash there ends the run).
        prefix: File name prefix.
        sd_prior: An SD-map prior in the MapTRv2 infos' ``annotation`` (:data:`SD_PRIORS`; None: none):
            ``sdtagnet`` adds SDTagNet's 11 ``osm_map_*`` keys (``sdtagnet.to_sdtagnet`` in the ROI,
            ways as (k, 3) float64 arrays).
        sd_maps: Folder with the OpenStreetMap snapshots (``openstreetmap_sd_maps/`` layout; None:
            ``<root>/openstreetmap_sd_maps``).
        sd_snapshot: Which snapshot: ``scene`` (each scene's recording week, the scene table's
            ``sd_snapshot``; PBF, needs pyosmium), ``latest``, a week (``2026-W06``) or ``paper_2026-05-03``.
        sd_road_height_m: How far below the base origin the SD map is put (SDTagNet's converter: 2.1); None:
            the scene's ``road_height_m`` (2.04-2.055 m).
        sd_relevant_tags_only: Leave out SDTagNet's not-relevant tag keys (its ``--remove-not-relevant-keys``).
        sd_repair_encoding: ``SDMap(repair_encoding=...)``: None (default: ``auto`` for the weekly snapshots,
            False for the 2026-05-03 files, the text as SDTagNet's converter read it), ``auto``, True, False.
        virtual: Also write the converter's ``Virtual`` lines (virtual lane borders; key ``virtual``).
        ignore_map_elevation: Flatten the map to z = 0 and put the vehicle's base frame *flat_base_height_m*
            above it (poses, labels and the SD prior), as SDTagNet's ``--ignore-map-elevation``. Converter
            groupings only; not with ``max_height_diff``.
        flat_base_height_m: The base frame's height above the flat map with *ignore_map_elevation* (2.1: that
            converter's).
        masked_elements: M3TR's HD-map masking (converter groupings, MapTRv2 infos): per sample and class key
            ``<key>_masked_indices`` (int array of positions) and ``<key>_masked`` (bool array). First entry
            ``all``, ``ego_lane``, ``ego_road``, ``random`` (one of :data:`masking.RANDOM_MASKING_LIST` per frame,
            seeded by the token) or ``random_whole_dataset`` (one sample per entry of that list); otherwise a list
            of converter type names or annotation keys masked as a whole. None: no mask keys.
        te_sampling: Points per traffic element (None: *sampling*).
        min_element_length: Elements of a converter grouping shorter than this (m) are left out.
        layout: :data:`LAYOUTS` (converter groupings).
        z_range: The z range the AFMN layout's 3D label caches name (its config's ``z_range``).
        infos_suffix: Suffix of the AFMN layout's info files (``kitscenes_map_infos_<split><suffix>.pkl``).
        max_frames: Only the frames with an index below this of each scene (None: all; bounded test runs, as
            AFMN's ``--max-frames``). In the manifest's config and the resume key only when set.
        frame_step: Only every n-th frame of each scene by frame index (``index % frame_step == 0``; as SDTagNet's
            ``--frame-step``, less memory and time). Converter groupings only (the benchmark outputs have
            ``stream_interval`` / ``eval_interval``). In the manifest's config and the resume key only when > 1.
        labels: The label recipe (:data:`LABEL_RECIPES`): ``default`` or ``paper-v2.0.0`` (the paper's
            converters' labels; implies ``use_imu=False`` and the profile's :data:`RECIPE_EXTRAS`).
        use_imu: Open the dataset with ``use_imu`` (IMU-refined ego motion where a scene allows it). None: the
            recipe's (default True, paper-v2.0.0 False).
    """

    splits: Tuple[str, ...] = ("train", "val")
    split_definition: Optional[str] = None
    include_map_change: bool = False
    include_overlap: bool = False
    scenes: Optional[Tuple[str, ...]] = None
    frame: str = "road"
    grouping: str = "maptr"
    crosswalks: str = "polygons"
    roi: Tuple[float, float, float, float] = (-30.0, -15.0, 30.0, 15.0)
    dims: int = 3
    centerline: bool = False
    lane_segments: bool = False
    sampling: str = "fixed20"
    chaining: str = "scene"
    max_height_diff: Optional[float] = 4.0
    cameras: Tuple[str, ...] = RING_CAMERAS
    stream_interval: int = SCORED_INTERVAL
    eval_interval: int = SCORED_INTERVAL
    drop_empty: bool = True
    city_gt: bool = True
    city_extent: str = "scenes"
    city_tile_m: float = 400.0
    workers: int = 4
    prefix: str = "kitscenes"
    sd_prior: Optional[str] = None
    sd_maps: Optional[str] = None
    sd_snapshot: str = "scene"
    sd_road_height_m: Optional[float] = 2.1
    sd_relevant_tags_only: bool = False
    sd_repair_encoding: Union[bool, str, None] = None
    virtual: bool = False
    ignore_map_elevation: bool = False
    flat_base_height_m: float = 2.1
    masked_elements: Optional[Tuple[str, ...]] = None
    te_sampling: Optional[str] = None
    min_element_length: float = 0.05
    layout: str = "maptrv2"
    z_range: Optional[Tuple[float, float]] = None
    infos_suffix: str = ""
    max_frames: Optional[int] = None
    frame_step: int = 1
    labels: str = "default"
    use_imu: Optional[bool] = None

    def __post_init__(self) -> None:
        if not self.default_split_definition and (self.include_map_change or self.include_overlap):
            raise ValueError("include_map_change and include_overlap are for the default split definition; with "
                             f"{self.split_definition} its splits say which scenes go where (name them in splits)")
        xmin, ymin, xmax, ymax = (float(v) for v in self.roi)
        if not (xmin < 0 < xmax and ymin < 0 < ymax):
            raise ValueError(f"roi must contain the ego origin (xmin < 0 < xmax, ymin < 0 < ymax), got {self.roi}")
        object.__setattr__(self, "roi", (xmin, ymin, xmax, ymax))
        if self.dims not in (2, 3):
            raise ValueError("dims must be 2 or 3")
        if not is_sampling(self.sampling):
            raise ValueError(f"sampling must be one of {SAMPLINGS} or fixed<N>")
        if self.te_sampling is not None and not is_sampling(self.te_sampling):
            raise ValueError(f"te_sampling must be None, one of {SAMPLINGS} or fixed<N>")
        if self.chaining not in ("scene", "frame"):
            raise ValueError("chaining must be 'scene' or 'frame'")
        if self.stream_interval < 1 or self.eval_interval < 1:
            raise ValueError("intervals must be >= 1")
        if self.city_extent not in ("scenes", "full"):
            raise ValueError("city_extent must be 'scenes' or 'full'")
        if not self.cameras:
            raise ValueError("at least one camera")
        if self.frame not in ("road", "base"):
            raise ValueError("frame must be 'road' or 'base'")
        if self.grouping not in GROUPINGS:
            raise ValueError(f"grouping must be one of {GROUPINGS}")
        if self.crosswalks not in ("polygons", "lines"):
            raise ValueError("crosswalks must be 'polygons' or 'lines'")
        if self.sd_prior is not None and self.sd_prior not in SD_PRIORS:
            raise ValueError(f"sd_prior must be None or one of {SD_PRIORS}")
        if self.sd_repair_encoding not in (None, True, False, "auto"):
            raise ValueError("sd_repair_encoding must be None, True, False or 'auto'")
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        converter_only = [name for name, on in (("virtual", self.virtual), ("ignore_map_elevation",
                          self.ignore_map_elevation), ("masked_elements", self.masked_elements is not None),
                          ("layout='afmn'", self.layout == "afmn")) if on]
        if converter_only and self.grouping == "maptr":
            raise ValueError(f"{', '.join(converter_only)} need a converter grouping (default, m3tr, "
                             "road_border_merged, maptr_simple), not the benchmark preset 'maptr'")
        if self.ignore_map_elevation and self.max_height_diff is not None:
            raise ValueError("ignore_map_elevation flattens the map: no max_height_diff (--max-height-diff 0)")
        if self.masked_elements is not None:
            if not self.masked_elements:
                raise ValueError("masked_elements needs at least one entry")
            if self.layout != "maptrv2":
                raise ValueError("masked_elements are written into the MapTRv2 infos (layout 'maptrv2')")
        if not self.min_element_length >= 0:
            raise ValueError("min_element_length must be >= 0")
        if self.layout == "afmn" and self.dims == 3 and (self.z_range is None or len(self.z_range) != 2
                                                         or not self.z_range[0] < self.z_range[1]):
            raise ValueError("layout 'afmn' in 3D needs a strictly increasing z_range")
        if not self.sd_snapshot:
            raise ValueError("sd_snapshot must name a snapshot ('scene', 'latest', a week or 'paper_2026-05-03')")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be >= 1 (None: all frames)")
        if self.frame_step < 1:
            raise ValueError("frame_step must be >= 1")
        if self.frame_step > 1 and self.benchmark_labels:
            raise ValueError("frame_step needs a converter grouping; the benchmark outputs take --stream-interval "
                             "and --eval-interval")
        if self.labels not in LABEL_RECIPES:
            raise ValueError(f"unknown label recipe {self.labels!r}, one of {LABEL_RECIPES}")
        if self.labels == PAPER_RECIPE and self.eval_interval != SCORED_INTERVAL:
            raise ValueError("labels='paper-v2.0.0' scores the paper's frames (every 4th sample of the info list); "
                             "eval_interval does not apply")
        if self.labels == PAPER_RECIPE and self.use_imu:
            raise ValueError("labels='paper-v2.0.0' uses the poses alone (use_imu=False); use_imu=True is the "
                             "default recipe")
        if (self.centerline or self.lane_segments) and self.grouping != "maptr":
            raise ValueError("centerline and lane_segments need the maptr grouping (the converter groupings have "
                             "Centerline)")

    @classmethod
    def profile(cls, name: str, **overrides) -> "ExportConfig":
        """The config of a named preset (:data:`PROFILES`), with *overrides*."""
        if name not in PROFILES:
            raise ValueError(f"unknown profile {name!r}, one of {tuple(PROFILES)}")
        extras = RECIPE_EXTRAS.get((name, overrides.get("labels", "default")), {})
        clash = {k: (v, overrides[k]) for k, v in extras.items() if k in overrides and overrides[k] != v}
        if clash:
            raise ValueError(f"labels={overrides['labels']!r} with profile {name} sets "
                             + ", ".join(f"{k}={want!r} (given: {got!r})" for k, (want, got) in clash.items())
                             + "; leave these options out, or use labels='default'")
        return cls(**{**PROFILES[name], **extras, **overrides})

    @property
    def default_split_definition(self) -> bool:
        """Whether the splits are the default definition's (the release folders)."""
        return self.split_definition in (None, "default", "v2.0.0_default_geosplit")

    @property
    def benchmark_labels(self) -> bool:
        """The MapTR classes (``grouping="maptr"``): all outputs. Otherwise only the MapTRv2 infos."""
        return self.grouping == "maptr"

    @property
    def line_types(self) -> Tuple[str, ...]:
        """Converter line types of a converter grouping (``Virtual`` only with :attr:`virtual`)."""
        from kitscenes.map import GROUPING_CLASSES

        return tuple(t for t in GROUPING_CLASSES[API_GROUPING[self.grouping]] if t != "Virtual" or self.virtual)

    @property
    def classes(self) -> Tuple[str, ...]:
        """The annotation keys: the MapTR classes in MapTR's order, or the snake_case line types and ``te_`` +
        traffic element types of a converter grouping."""
        if self.benchmark_labels:
            return MAPTR_CLASS_ORDER if self.centerline else MAPTR_CLASS_ORDER[:3]
        from kitscenes.map import TE_TYPES

        return tuple(type_key(t) for t in self.line_types) + tuple("te_" + type_key(t) for t in TE_TYPES)

    @property
    def imu(self) -> bool:
        """``use_imu`` resolved: the recipe's unless given (default True, paper-v2.0.0 False)."""
        return self.labels != PAPER_RECIPE if self.use_imu is None else bool(self.use_imu)

    @property
    def roi_size(self) -> Tuple[float, float]:
        return self.roi[2] - self.roi[0], self.roi[3] - self.roi[1]

    @property
    def points(self):
        """The kitscenes sampling of :attr:`sampling`."""
        return sampling_of(self.sampling)

    @property
    def te_points(self):
        """The kitscenes sampling of traffic elements (:attr:`te_sampling`, else :attr:`sampling`)."""
        return sampling_of(self.te_sampling or self.sampling)

    @property
    def repair_encoding(self) -> Union[bool, str]:
        """:attr:`sd_repair_encoding` resolved: None -> False for the 2026-05-03 files, ``auto`` otherwise."""
        if self.sd_repair_encoding is not None:
            return self.sd_repair_encoding
        return False if self.sd_snapshot in ("paper", "paper_2026-05-03") else "auto"

    def region(self):
        """The ROI as a ``kitscenes.map.Region`` around the ego pose."""
        from kitscenes.map import Region

        xmin, ymin, xmax, ymax = self.roi
        return Region(ahead=xmax, behind=-xmin, left=ymax, right=-ymin)

    def label_spec(self):
        """The kitscenes ``MapLabelSpec``: the MapTR preset, or the converter grouping (map vertices, resampled
        after the sliver filter, see ``records.grouping_annotation``), with this ROI, dims, chaining and label
        recipe (passed only with an API that has recipes; ``paper-v2.0.0`` needs one)."""
        import kitscenes

        region = self.region()
        recipe = {}
        if self.labels != "default" or _api_has_recipes():
            recipe = {"recipe": self.labels}
        if self.benchmark_labels:
            return kitscenes.MapLabelSpec.maptr(
                centerline=self.centerline, dims=self.dims, sampling=self.points, chaining=self.chaining,
                max_height_diff=self.max_height_diff, region=region, crosswalks=self.crosswalks, **recipe)
        return kitscenes.MapLabelSpec(
            grouping=API_GROUPING[self.grouping], region=region, dims=self.dims, sampling=None, te_sampling=None,
            classes=self.line_types, crosswalks=self.crosswalks, max_height_diff=self.max_height_diff,
            chaining=self.chaining, ignore_elevation=self.ignore_map_elevation, **recipe)

    def mask_specs(self) -> Tuple[Tuple[str, ...], ...]:
        """The masking variants per frame: one, or :data:`masking.RANDOM_MASKING_LIST` for
        ``random_whole_dataset`` (None-free; empty without masking). ``random`` stays ``("random",)``."""
        from kitscenes_map_converter.masking import RANDOM_MASKING_LIST

        if self.masked_elements is None:
            return ()
        if "random_whole_dataset" in self.masked_elements:
            return tuple(tuple(v) for v in RANDOM_MASKING_LIST)
        return (tuple(self.masked_elements),)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if d["split_definition"] is not None:
            d["split_definition"] = str(d["split_definition"])
        if d["max_frames"] is None:  # a test option: only named when set (a full run's manifest does not name it)
            del d["max_frames"]
        if d["frame_step"] == 1:
            del d["frame_step"]
        d["use_imu"] = self.imu
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def _api_has_recipes() -> bool:
    """Whether the kitscenes API knows label recipes (``kitscenes.map.LABEL_RECIPES``)."""
    try:
        from kitscenes.map import LABEL_RECIPES  # noqa: F401
    except ImportError:
        return False
    return True


def type_key(name: str) -> str:
    """Converter type name -> annotation key (MapQR's): ``"RoadBorder"`` -> ``"road_border"``, ``"TLCar"`` ->
    ``"tl_car"``, ``"Symbol30"`` -> ``"symbol30"``."""
    import re

    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()
