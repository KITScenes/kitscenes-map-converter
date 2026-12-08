import numpy as np

from kitscenes_map_converter.tracks import TrackAssigner, scene_tracks


def line(x0, x1, y=0.0):
    return np.column_stack([np.linspace(x0, x1, 20), np.full(20, y)])


def test_element_keeps_id_over_a_gap():
    a = TrackAssigner("exact")
    f0 = a.update({"divider": [((1, 2), line(0, 10)), ((3,), line(0, 10, 5))]})
    f1 = a.update({"divider": [((3,), line(0, 10, 5))]})  # (1, 2) left the box
    f2 = a.update({"divider": [((7,), line(0, 10, 9)), ((1, 2), line(5, 15))]})  # and came back
    assert f0["divider"] == [0, 1]
    assert f1["divider"] == [1]
    assert f2["divider"] == [2, 0]


def test_pieces_of_one_chain_tie_break_by_chamfer():
    a = TrackAssigner("exact")
    a.update({"divider": [((5,), line(0, 10)), ((5,), line(20, 30))]})
    out = a.update({"divider": [((5,), line(21, 31)), ((5,), line(1, 11))]})
    assert out["divider"] == [1, 0]
    # one piece left: it goes to the closer track, the other track stays open
    out = a.update({"divider": [((5,), line(2, 12))]})
    assert out["divider"] == [0]


def test_exact_mode_needs_the_same_members():
    a = TrackAssigner("exact")
    a.update({"boundary": [((1, 2, 3), line(0, 10))]})
    assert a.update({"boundary": [((1, 2), line(0, 10))]})["boundary"] == [1]


def test_overlap_mode_follows_shared_members():
    a = TrackAssigner("overlap")
    a.update({"boundary": [((1, 2, 3), line(0, 10)), ((8, 9), line(0, 10, 3))]})
    out = a.update({"boundary": [((2, 3, 4), line(1, 11)), ((9,), line(0, 10, 3))]})
    assert out["boundary"] == [0, 1]


def test_classes_are_independent_and_ids_dense():
    a = TrackAssigner("exact")
    out = a.update({"divider": [((1,), line(0, 1))], "ped_crossing": [((1,), line(0, 1))]})
    assert out == {"divider": [0], "ped_crossing": [0]}
    assert a.num_tracks("divider") == 1


def test_scene_tracks_uses_world_frame():
    T0, T1 = np.eye(4), np.eye(4)
    T1[0, 3] = 10.0  # moved 10 m forward: the same world line is 10 m further back in the ego frame
    el = lambda x0, x1: {"points": np.column_stack([line(x0, x1), np.zeros(20)]).astype(np.float32), "ids": (4,), "piece": 0}
    frames = [{"T_world_ego": T0, "gt": {"divider": [el(0, 10), el(20, 30)]}},
              {"T_world_ego": T1, "gt": {"divider": [el(10, 20), el(-10, 0)]}}]
    ids = scene_tracks(frames, ["divider"], "exact")
    assert ids[1]["divider"] == [1, 0]
