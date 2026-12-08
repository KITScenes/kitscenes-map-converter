"""Small numpy geometry for vector-map ground truth: box test, ring area, Chamfer distance (xy).

Points are (N, D) arrays with D = 2 or 3. Cutting to the box is the kitscenes API's (``MapLabelSpec.labels``).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

Box = Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax


def is_closed(points: np.ndarray) -> bool:
    """First point == last point (exactly), with at least 4 points."""
    return len(points) >= 4 and bool(np.array_equal(points[0], points[-1]))


def inside_box(points: np.ndarray, box: Box, tol: float = 0.0) -> bool:
    """Whether every point lies in *box* (xy), up to *tol* metres."""
    xmin, ymin, xmax, ymax = box
    x, y = points[:, 0], points[:, 1]
    return bool(np.all((x >= xmin - tol) & (x <= xmax + tol) & (y >= ymin - tol) & (y <= ymax + tol)))


def signed_area(ring: np.ndarray) -> float:
    """Signed xy area of a ring (closed or not); positive = counter-clockwise."""
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def chamfer_xy(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer distance in xy: the mean of the two directed mean nearest-point distances."""
    d = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)
    return 0.5 * float(d.min(axis=1).mean() + d.min(axis=0).mean())
