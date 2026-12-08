"""The lanelet2 check of an export: any KITScenes build from 1.2.3+kitscenes3 on for the default recipe (the API pins
1.2.3+kitscenes4), exactly 1.2.3+kitscenes3 for paper-v2.0.0 (the API's check_label_recipe)."""

import importlib

import pytest

from kitscenes_map_converter import ExportConfig

export_module = importlib.import_module("kitscenes_map_converter.export")


@pytest.fixture
def installed(monkeypatch):
    pytest.importorskip("lanelet2.ml_converter", reason="needs a lanelet2 build with the ML converter")
    from kitscenes.map import _lanelet2

    def install(version):
        monkeypatch.setattr(export_module, "lanelet2_version", lambda: version)
        monkeypatch.setattr(_lanelet2, "_installed_version", lambda: version)

    return install


@pytest.mark.parametrize("version", ["1.2.3+kitscenes3", "1.2.3+kitscenes4", "1.2.3+kitscenes5", "1.3.0"])
def test_default_recipe_takes_kitscenes3_and_newer(installed, version):
    installed(version)
    export_module.check_lanelet2(ExportConfig())


@pytest.mark.parametrize("version", ["1.2.3+kitscenes2", "1.2.3", None])
def test_older_builds_are_refused(installed, version):
    from kitscenes.map import MissingDependencyError

    installed(version)
    with pytest.raises(MissingDependencyError, match=r"1\.2\.3\+kitscenes3 or newer"):
        export_module.check_lanelet2(ExportConfig())


def test_paper_recipe_needs_kitscenes3(installed):
    from kitscenes.map import LANELET2_BUILD, LANELET2_PAPER_BUILD, MissingDependencyError

    assert LANELET2_PAPER_BUILD == "1.2.3+kitscenes3" != LANELET2_BUILD
    paper = ExportConfig(labels="paper-v2.0.0")
    installed(LANELET2_PAPER_BUILD)
    export_module.check_lanelet2(paper)
    for version in (LANELET2_BUILD, "1.2.3+kitscenes5"):
        installed(version)
        with pytest.raises(MissingDependencyError, match=r"needs lanelet2 1\.2\.3\+kitscenes3 exactly") as err:
            export_module.check_lanelet2(paper)
        assert "releases/tag/1.2.3-kitscenes3" in str(err.value)
