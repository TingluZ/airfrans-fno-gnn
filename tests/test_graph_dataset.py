import numpy as np

from afrans.graph_dataset import edges_from_quads


def _undirected(edge_index):
    return {tuple(sorted(e)) for e in edge_index.T.tolist()}


def test_single_quad_gives_its_four_sides_not_diagonals():
    """VTK stores quad vertices in cyclic order, so the sides are consecutive
    pairs. The diagonals (0-2, 1-3) are not mesh edges."""
    ei = edges_from_quads([[0, 1, 2, 3]], n_nodes=4)

    assert ei.shape == (2, 8)
    assert _undirected(ei) == {(0, 1), (1, 2), (2, 3), (0, 3)}


def test_shared_side_is_not_duplicated():
    """Two quads sharing the side 1-4: 4 + 4 sides - 1 shared = 7 undirected."""
    ei = edges_from_quads([[0, 1, 4, 3], [1, 2, 5, 4]], n_nodes=6)

    assert len(_undirected(ei)) == 7
    assert ei.shape[1] == 14


def test_edge_index_is_symmetric_long_and_has_no_self_loops():
    ei = edges_from_quads([[0, 1, 4, 3], [1, 2, 5, 4]], n_nodes=6)

    directed = set(map(tuple, ei.T.tolist()))
    assert all((j, i) in directed for i, j in directed)
    assert all(i != j for i, j in directed)
    assert ei.dtype.is_floating_point is False and str(ei.dtype) == "torch.int64"


def test_works_when_ids_exceed_int32_key_range():
    """The dedupe packs each edge into one integer (lo * n_nodes + hi);
    it must not overflow for realistic mesh sizes."""
    n = 200_000
    ei = edges_from_quads(np.array([[n - 4, n - 3, n - 2, n - 1]], dtype=np.uint32), n_nodes=n)
    assert ei.max().item() == n - 1
    assert ei.shape[1] == 8


def test_graph_cache_builds_once_and_round_trips(tmp_path, monkeypatch):
    import torch
    from torch_geometric.data import Data

    import afrans.graph_dataset as gd

    calls = []

    def fake_build(name, normaliser, k, graph, wall_shear=False):
        calls.append(name)
        return Data(x=torch.randn(5, 7), edge_index=torch.tensor([[0, 1], [1, 0]]),
                    y=torch.randn(5, 4), pos=torch.randn(5, 2),
                    surface=torch.tensor([True, False, False, False, False]))

    monkeypatch.setattr(gd, "build_graph", fake_build)
    ds = gd.AirfRANSGraphDataset(["sim_a"], normaliser=None, cache_dir=tmp_path / "knn8")
    first, second = ds[0], ds[0]

    assert calls == ["sim_a"]  # the second epoch reads the file
    assert second.edge_index.dtype == torch.long  # stored as int32, PyG needs int64
    for key in ("x", "edge_index", "y", "pos", "surface"):
        assert torch.equal(first[key], second[key])


def test_wall_shear_rebuilds_a_cache_entry_made_without_it(tmp_path, monkeypatch):
    """One cache folder serves runs with and without the shear output: a graph
    cached without data.wss is rebuilt once for a shear run, then read back."""
    import torch
    from torch_geometric.data import Data

    import afrans.graph_dataset as gd

    calls = []

    def fake_build(name, normaliser, k, graph, wall_shear=False):
        calls.append(wall_shear)
        d = Data(x=torch.randn(5, 7), edge_index=torch.tensor([[0, 1], [1, 0]]),
                 y=torch.randn(5, 4), pos=torch.randn(5, 2),
                 surface=torch.tensor([True, False, False, False, False]))
        if wall_shear:
            d.wss = torch.randn(5, 2)
        return d

    monkeypatch.setattr(gd, "build_graph", fake_build)
    cache = tmp_path / "knn8"
    gd.AirfRANSGraphDataset(["sim_a"], None, cache_dir=cache)[0]           # plain run fills the cache
    ds = gd.AirfRANSGraphDataset(["sim_a"], None, cache_dir=cache, wall_shear=True)
    first, second = ds[0], ds[0]
    plain_again = gd.AirfRANSGraphDataset(["sim_a"], None, cache_dir=cache)[0]

    assert calls == [False, True]          # rebuilt once with the shear, then read from disk
    assert torch.equal(first.wss, second.wss)
    assert "wss" not in plain_again        # a plain run does not see it
