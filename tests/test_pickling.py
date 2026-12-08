import os
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

from kitscenes_map_converter import pickling

OBJ = {
    "f32": np.arange(6, dtype=np.float32).reshape(2, 3),
    "f64": np.eye(4),
    "i64": np.array([1, 2, 3]),
    "scalar": np.float32(1.5),
    "int": np.int64(7),
    "bool": np.bool_(True),
    "path": pathlib.Path("/a/b.jpg"),
    "nested": [{"x": np.zeros((0, 3), dtype=np.float32)}],
    "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
}


def test_round_trip_types():
    out = pickle.loads(pickling.dumps(OBJ))
    for k in ("f32", "f64", "i64", "fortran"):
        np.testing.assert_array_equal(out[k], OBJ[k])
        assert out[k].dtype == OBJ[k].dtype
        assert type(out[k]) is np.ndarray and out[k].flags.writeable
    assert type(out["scalar"]) is float and type(out["int"]) is int and type(out["bool"]) is bool
    assert out["path"] == "/a/b.jpg"
    assert out["nested"][0]["x"].shape == (0, 3)


def test_no_numpy2_module_paths():
    data = pickling.dumps(OBJ)
    assert b"numpy._core" not in data and b"multiarray" not in data and b"pathlib" not in data


def test_protocol_4():
    data = pickling.dumps(OBJ)
    assert data[:2] == b"\x80\x04"


NUMPY1 = os.environ.get("KITSCENES_MAP_CONVERTER_NUMPY1_PYTHON")


@pytest.mark.skipif(not NUMPY1, reason="set KITSCENES_MAP_CONVERTER_NUMPY1_PYTHON to a python with numpy 1.x")
def test_loads_under_numpy1(tmp_path):
    path = tmp_path / "x.pkl"
    pickling.dump(OBJ, path)
    code = ("import pickle, sys, numpy; assert numpy.__version__.startswith('1.'), numpy.__version__; "
            "d = pickle.load(open(sys.argv[1], 'rb')); d['f32'][0, 0] = 9; print(numpy.__version__, d['f64'].sum())")
    out = subprocess.run([NUMPY1, "-I", "-c", code, str(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[1] == "4.0"
