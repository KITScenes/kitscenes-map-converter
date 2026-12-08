"""Conventions and profiles of ExportConfig and the command line."""

import kitscenes
import pytest

from kitscenes_map_converter.cli import config_from_args, parse_args
from kitscenes_map_converter.config import PROFILES, ExportConfig, type_key


def test_benchmark_defaults():
    cfg = ExportConfig()
    assert cfg.cameras == tuple(kitscenes.CAMERA_RING_NAMES)
    assert cfg.cameras[:3] == ("camera_ring_front", "camera_ring_front_left", "camera_ring_front_right")
    assert (cfg.frame, cfg.grouping, cfg.crosswalks) == ("road", "maptr", "polygons")
    assert cfg.classes == ("divider", "ped_crossing", "boundary") and cfg.benchmark_labels
    spec = cfg.label_spec()
    assert (spec.grouping, spec.crosswalks, spec.max_height_diff, spec.te_classes) == ("maptr", "polygons", 4.0, ())
    assert config_from_args(parse_args(["root", "out"])) == cfg


def test_mapqr_profile():
    cfg = ExportConfig.profile("mapqr")
    assert (cfg.frame, cfg.grouping, cfg.crosswalks, cfg.chaining) == ("base", "default", "lines", "frame")
    assert cfg.max_height_diff is None and cfg.drop_empty and cfg.prefix == "ll2_custom" and not cfg.benchmark_labels
    assert cfg.cameras == tuple(kitscenes.CAMERA_RING_NAMES)
    # MapQR's config map_classes are annotation keys
    for key in ("road_border", "dashed", "solid_solid", "pedestrian_crossing", "te_stop_line", "te_tl_car",
                "te_ts_go_straight_or_right", "te_symbol30", "te_bike_symbol"):
        assert key in cfg.classes
    assert "virtual" not in cfg.classes
    spec = cfg.label_spec()
    assert spec.sampling is None and spec.te_sampling is None and spec.te_classes is None
    assert spec.line_class_names == cfg.line_types
    args = ["root", "out", "--profile", "mapqr", "--roi", "-30", "-15", "-5", "30", "15", "10"]
    assert config_from_args(parse_args(args)) == cfg
    over = config_from_args(parse_args(["root", "out", "--profile", "mapqr", "--frame", "road", "--max-height-diff", "4"]))
    assert over == ExportConfig.profile("mapqr", frame="road", max_height_diff=4.0)


def test_sdtagnet_profile():
    cfg = ExportConfig.profile("sdtagnet")
    mapqr = ExportConfig.profile("mapqr")
    # MapQR's layout, the map vertices, and SDTagNet's OpenStreetMap prior as its converter wrote it
    assert {k: v for k, v in cfg.to_dict().items() if not k.startswith("sd_") and k != "sampling"} == \
        {k: v for k, v in mapqr.to_dict().items() if not k.startswith("sd_") and k != "sampling"}
    assert cfg.sampling == "vertices" and cfg.points is None
    # the release's weekly snapshots by default (repair auto); the paper's files with the paper recipe, text as read then
    assert (cfg.sd_prior, cfg.sd_snapshot, cfg.sd_road_height_m, cfg.repair_encoding) == ("sdtagnet", "scene", 2.1, "auto")
    assert ExportConfig.profile("sdtagnet", sd_snapshot="paper_2026-05-03").repair_encoding is False
    assert mapqr.sd_prior is None and ExportConfig().sd_prior is None
    args = ["root", "out", "--profile", "sdtagnet", "--roi", "-30", "-15", "-5", "30", "15", "10"]
    assert config_from_args(parse_args(args)) == cfg
    over = config_from_args(parse_args(["r", "o", "--profile", "sdtagnet", "--sd-snapshot", "paper_2026-05-03",
                                        "--sd-road-height-m", "scene", "--sd-repair-encoding", "true",
                                        "--sd-maps", "/x", "--sd-relevant-tags-only"]))
    assert over == ExportConfig.profile("sdtagnet", sd_snapshot="paper_2026-05-03", sd_road_height_m=None,
                                        sd_repair_encoding=True, sd_maps="/x", sd_relevant_tags_only=True)
    assert config_from_args(parse_args(["r", "o", "--profile", "sdtagnet", "--sd-prior", "none"])).sd_prior is None
    region = cfg.region()
    assert (region.ahead, region.behind, region.left, region.right) == (30.0, 30.0, 15.0, 15.0)


def test_restored_options():
    """The options of SDTagNet's KITScenes converter, general for every converter grouping."""
    cfg = config_from_args(parse_args(["r", "o", "--profile", "mapqr", "--grouping", "maptr_simple", "--virtual",
                                       "--ignore-map-elevation", "--masked-elements", "Solid", "TSStop"]))
    assert cfg.grouping == "maptr_simple" and cfg.virtual and cfg.ignore_map_elevation
    assert cfg.masked_elements == ("Solid", "TSStop") and cfg.mask_specs() == (("Solid", "TSStop"),)
    assert cfg.line_types == ("RoadBorder", "Divider", "Virtual", "Centerline", "BikeCenterline", "Unknown",
                              "DrivableArea", "PedestrianCrossing")
    assert "virtual" in cfg.classes and "virtual" not in ExportConfig.profile("mapqr").classes
    assert cfg.label_spec().grouping == "maptr" and cfg.label_spec().ignore_elevation
    whole = ExportConfig.profile("mapqr", masked_elements=("random_whole_dataset",))
    assert len(whole.mask_specs()) == 7 and whole.mask_specs()[0] == ("ego_lane",)
    assert ExportConfig(sampling="fixed60").points.n == 60 and ExportConfig(sampling="fixed60", te_sampling="fixed20").te_points.n == 20
    for bad in (dict(virtual=True), dict(ignore_map_elevation=True, grouping="maptr"),
                dict(grouping="default", ignore_map_elevation=True),  # max_height_diff 4 of the benchmark preset
                dict(grouping="default", masked_elements=()), dict(sampling="fixed1"), dict(layout="x")):
        with pytest.raises(ValueError):
            ExportConfig(**bad)


def test_afmn_profile():
    cfg = ExportConfig.profile("afmn")
    assert (cfg.layout, cfg.frame, cfg.grouping, cfg.crosswalks, cfg.roi_size) == ("afmn", "base", "default", "lines",
                                                                                  (100.0, 50.0))
    assert (cfg.sampling, cfg.te_sampling, cfg.z_range, cfg.drop_empty) == ("fixed60", "fixed20", (-5.0, 10.0), True)
    from kitscenes_map_converter.writers.afmn import class_of, label_set_name

    assert label_set_name(cfg) == "default_100x50_3d_v1"
    assert label_set_name(ExportConfig.profile("afmn", dims=2, grouping="maptr_simple")) == "maptr_simple_100x50"
    simple = ExportConfig.profile("afmn", grouping="maptr_simple")
    assert [class_of(k, simple) for k in ("road_border", "divider", "pedestrian_crossing", "centerline")] == \
        ["boundary", "divider", "ped_crossing", None]
    assert class_of("te_ts_misc", cfg) is None and class_of("te_stop_line", cfg) == "te_stop_line"
    assert class_of("te_ts_crossbuck", cfg) == "te_ts_crossbuck"
    assert len([k for k in cfg.classes if class_of(k, cfg)]) == 54  # AFMN's 54 classes (taxonomy v3)


def test_profiles_are_presets_of_fields():
    fields = set(ExportConfig.__dataclass_fields__)
    for name, preset in PROFILES.items():
        assert set(preset) <= fields, name
        ExportConfig.profile(name)
    with pytest.raises(ValueError, match="unknown profile"):
        ExportConfig.profile("nope")


@pytest.mark.parametrize("kw", [dict(frame="lidar"), dict(grouping="maptr_x"), dict(crosswalks="rings"),
                                dict(sd_prior="osm"), dict(sd_repair_encoding="yes"), dict(sd_snapshot=""),
                                dict(grouping="m3tr", centerline=True), dict(grouping="default", lane_segments=True)])
def test_invalid(kw):
    with pytest.raises(ValueError):
        ExportConfig(**kw)


def test_type_key():
    assert [type_key(t) for t in ("RoadBorder", "TLCar", "Symbol30", "TSGoStraightOrRight", "BikeMarkingDashed")] == [
        "road_border", "tl_car", "symbol30", "ts_go_straight_or_right", "bike_marking_dashed"]


def test_roi_forms():
    def roi(*v):
        return config_from_args(parse_args(["r", "o", "--roi", *map(str, v)])).roi

    assert roi(60, 30) == roi(-30, -15, 30, 15) == roi(-30, -15, -5, 30, 15, 10) == (-30.0, -15.0, 30.0, 15.0)
    with pytest.raises(ValueError):
        roi(1, 2, 3)


def test_scenes_option():
    cfg = config_from_args(parse_args(["r", "o", "--scenes", "a", "b"]))
    assert cfg.scenes == ("a", "b") and ExportConfig().scenes is None


def test_drop_empty_is_the_default_of_every_profile():
    for name in PROFILES:
        assert ExportConfig.profile(name).drop_empty, name
        assert not ExportConfig.profile(name, drop_empty=False).drop_empty


def test_label_recipes():
    assert ExportConfig().labels == "default" and ExportConfig().imu
    assert not ExportConfig(use_imu=False).imu
    paper = ExportConfig(labels="paper-v2.0.0")
    assert not paper.imu and paper.to_dict()["use_imu"] is False
    with pytest.raises(ValueError, match="use_imu"):
        ExportConfig(labels="paper-v2.0.0", use_imu=True)
    with pytest.raises(ValueError, match="unknown label recipe"):
        ExportConfig(labels="paper")
    sd = ExportConfig.profile("sdtagnet", labels="paper-v2.0.0")
    assert (sd.virtual, sd.sd_snapshot, sd.sd_road_height_m, sd.min_element_length) == (True, "paper_2026-05-03", 2.1,
                                                                                         0.0)
    assert ExportConfig.profile("sdtagnet", labels="paper-v2.0.0", virtual=True).virtual
    with pytest.raises(ValueError, match="sd_snapshot"):
        ExportConfig.profile("sdtagnet", labels="paper-v2.0.0", sd_snapshot="scene")
    default = ExportConfig.profile("sdtagnet")
    assert (default.virtual, default.sd_snapshot) == (False, "scene")
    mapqr = ExportConfig.profile("mapqr", labels="paper-v2.0.0")
    assert not mapqr.virtual and not mapqr.imu


def test_frame_step():
    assert ExportConfig.profile("sdtagnet", frame_step=5).to_dict()["frame_step"] == 5
    assert "frame_step" not in ExportConfig.profile("sdtagnet").to_dict()
    with pytest.raises(ValueError, match="converter grouping"):
        ExportConfig(frame_step=2)
    with pytest.raises(ValueError):
        ExportConfig.profile("mapqr", frame_step=0)


def test_cli_recipe_and_empty_options():
    from kitscenes_map_converter.cli import config_from_args, parse_args

    cfg = config_from_args(parse_args(["r", "o", "--profile", "sdtagnet", "--labels", "paper-v2.0.0"]))
    assert cfg.labels == "paper-v2.0.0" and not cfg.imu and cfg.virtual and cfg.sd_snapshot == "paper_2026-05-03"
    assert not config_from_args(parse_args(["r", "o", "--no-imu"])).imu
    assert config_from_args(parse_args(["r", "o"])).drop_empty
    assert not config_from_args(parse_args(["r", "o", "--keep-empty"])).drop_empty
    assert config_from_args(parse_args(["r", "o", "--profile", "mapqr", "--frame-step", "3"])).frame_step == 3
