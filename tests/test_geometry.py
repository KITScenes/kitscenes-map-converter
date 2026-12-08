import numpy as np

from kitscenes_map_converter import geometry


def test_chamfer():
    a = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert geometry.chamfer_xy(a, a) == 0.0
    assert abs(geometry.chamfer_xy(a, a + [0.0, 1.0]) - 1.0) < 1e-12
