"""Work functions of the supervisor tests (imported by name in the spawned workers)."""

import os
import time

#: Set after this module was imported in the test process: a worker spawned later fails to import it.
BREAK_IMPORT_ENV = "KITSCENES_MAP_CONVERTER_TEST_BREAK_IMPORT"
if os.environ.get(BREAK_IMPORT_ENV):
    raise ImportError("broken on purpose (worker start test)")


def square(x, sleep=0.0):
    time.sleep(sleep)
    return {"x": x, "square": x * x, "pid": os.getpid()}


def fails(x):
    raise ValueError(f"bad input {x}")
