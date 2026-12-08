"""Real-data tests read a KITScenes copy (never written to); outputs go to pytest's tmp_path (``--basetemp``).

Environment:
    KITSCENES_TESTSET: root of an extracted KITScenes copy (a few scenes per split); unset: those tests skip
    KITSCENES_TESTSET_ZIP: the same in the release zip format
    KITSCENES_CITY_MAPS: folder with <City>.osm city maps (city GT tests; default: <root>/lanelet2_hd_maps)
    KITSCENES_MAP_CONVERTER_NUMPY1_PYTHON: a python with numpy 1.x (numpy-1 load tests)
"""

import os
import warnings

import pytest


def _root(var):
    path = os.environ.get(var)
    return path if path and os.path.isdir(os.path.join(path, "data")) else None


ROOT_EXTRACTED = _root("KITSCENES_TESTSET")
ROOT_ZIP = _root("KITSCENES_TESTSET_ZIP")
CITY_MAPS = os.environ.get("KITSCENES_CITY_MAPS")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
