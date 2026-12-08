import numpy as np

from kitscenes_map_converter.writers.citygt import chains_from_pairs, join_members, tile_cells


def test_chains_path_and_cycle():
    pairs = {(1, 2): 1, (2, 3): 2, (10, 11): 1, (11, 12): 1, (10, 12): 1}
    chains = chains_from_pairs({1, 2, 3, 10, 11, 12, 99}, pairs)
    assert ([1, 2, 3], False) in chains
    assert ([10, 11, 12], True) in chains
    assert ([99], False) in chains


def test_fork_keeps_the_links_most_tiles_agree_on():
    # 2 continues to 3 in two tiles and to 4 in one: 2-4 is dropped, 4 is its own chain
    chains = chains_from_pairs({1, 2, 3, 4}, {(1, 2): 3, (2, 3): 2, (2, 4): 1})
    assert sorted(chains) == [([1, 2, 3], False), ([4], False)]


def test_join_members_orients_and_splits_at_gaps():
    geo = {1: np.array([[5.0, 0], [0, 0]]), 2: np.array([[5.0, 0], [10, 0]]), 3: np.array([[20.0, 0], [10, 0]]),
           4: np.array([[30.0, 0], [40, 0]])}
    out = join_members([1, 2, 3, 4], False, geo.__getitem__)
    assert [ids for ids, _ in out] == [[1, 2, 3], [4]]
    np.testing.assert_array_equal(out[0][1][:, 0], [0, 5, 10, 20])


def test_join_closed_ring():
    geo = {1: np.array([[0.0, 0], [10, 0], [10, 10]]), 2: np.array([[10.0, 10], [0, 10], [0, 0]])}
    (ids, pts), = join_members([1, 2], True, geo.__getitem__)
    assert np.array_equal(pts[0], pts[-1]) and len(pts) == 5


def test_tile_cells_cover_the_buffer():
    cells = tile_cells(np.array([[50.0, 50.0]]), 100.0, 20.0)
    assert cells == [(0, 0)]
    cells = tile_cells(np.array([[95.0, 50.0]]), 100.0, 20.0)
    assert {(0, 0), (1, 0)} <= set(cells)
