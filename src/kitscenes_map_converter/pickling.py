"""Pickles that load under numpy 1.x as well as numpy 2.

A numpy 2 ndarray pickles as ``numpy._core.multiarray._reconstruct``, a module
numpy < 1.26 does not have (``ModuleNotFoundError: numpy._core``), and the
map-learning projects pin numpy 1.21-1.26. :func:`dump` writes every ndarray as
``numpy.ndarray`` plus its raw bytes (``ndarray.__setstate__``) and numpy
scalars as Python numbers, so the file only refers to ``numpy.ndarray`` and
``numpy.dtype``, which every numpy version has. Protocol 4 (Python >= 3.4).
"""

from __future__ import annotations

import io
import os
import pickle
from pathlib import PurePath
from typing import Any

import numpy as np

PROTOCOL = 4


class _Numpy1Pickler(pickle.Pickler):
    def reducer_override(self, obj: Any):  # noqa: D401 - pickle hook
        if type(obj) is np.ndarray:
            if obj.dtype.hasobject:
                raise TypeError("object arrays are not written (they would pickle their items by reference)")
            arr = np.ascontiguousarray(obj)
            # ndarray((0,), 'b').__setstate__((version, shape, dtype, is_fortran, raw bytes))
            return (np.ndarray, ((0,), "b"), (1, arr.shape, arr.dtype, False, arr.tobytes()))
        if isinstance(obj, np.generic):
            return (type(obj.item()), (obj.item(),))
        if isinstance(obj, PurePath):  # pathlib's module moved in Python 3.13 (pathlib._local)
            return (str, (str(obj),))
        return NotImplemented


def dumps(obj: Any) -> bytes:
    """*obj* as numpy-1-loadable pickle bytes (protocol 4)."""
    buf = io.BytesIO()
    _Numpy1Pickler(buf, protocol=PROTOCOL).dump(obj)
    return buf.getvalue()


def dump(obj: Any, path: "str | os.PathLike[str]") -> None:
    """Write *obj* to *path* as a numpy-1-loadable pickle (written to a temporary file, then renamed)."""
    path = os.fspath(path)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        _Numpy1Pickler(fh, protocol=PROTOCOL).dump(obj)
    os.replace(tmp, path)


def load(path: "str | os.PathLike[str]") -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)
