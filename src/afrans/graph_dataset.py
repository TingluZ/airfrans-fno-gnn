"""
Graph dataset: AirfRANS simulations as PyG graphs, one node per mesh point.

Two ways to connect the nodes (`graph=`):
  "knn"  -- k nearest neighbours in (x, y); a proxy for connectivity
  "mesh" -- the real CFD mesh: the four sides of every quadrilateral cell

Graphs are built lazily (one per __getitem__ call, every epoch) rather than
pre-built and stored: a k-NN edge_index alone is ~26 MB per simulation, and
holding all 720 training graphs in memory at once would be ~19 GB.
Rebuilding is cheap (~0.4 s for k-NN, ~0.04 s for the mesh graph).

Normalisation reuses the same normaliser.npz the FNO trained with: it was
deliberately fit on points, so both models share one fair normalisation.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from afrans.config import CF_SCALE, DATA_ROOT, FEATURES, POS, SURFACE, TARGETS

VTK_QUAD = 9


def edges_from_quads(quads, n_nodes):
    """(n_cells, 4) quad vertex ids -> (2, E) directed edge_index, both directions.

    VTK stores a quad's vertices in cyclic order, so its sides are consecutive
    pairs (0-1, 1-2, 2-3, 3-0) -- not the diagonals. Cells share sides, so
    duplicates are removed before both directions are added.
    """
    q = np.asarray(quads, dtype=np.int64)
    a = np.concatenate([q[:, 0], q[:, 1], q[:, 2], q[:, 3]])
    b = np.concatenate([q[:, 1], q[:, 2], q[:, 3], q[:, 0]])
    # one integer per undirected edge: np.unique on a 1-D key is ~15x faster than on rows
    key = np.unique(np.minimum(a, b) * n_nodes + np.maximum(a, b))
    lo, hi = key // n_nodes, key % n_nodes
    return torch.from_numpy(np.stack([np.concatenate([lo, hi]),
                                      np.concatenate([hi, lo])])).long()


def mesh_edges(s):
    cells = s.internal.cells_dict
    if [int(c) for c in cells] != [VTK_QUAD]:
        raise ValueError(f"expected an all-quad mesh, got cell types {list(cells)}")
    return edges_from_quads(cells[VTK_QUAD], s.position.shape[0])


def knn_edges(pos, k):
    N = pos.shape[0]
    _, idx = cKDTree(pos).query(pos, k=k+1)
    idx = idx[:, 1:] # drop self -- column 0 of every row is always the point itself

    src = np.repeat(np.arange(N), k) # repeat points' index k times (k nearest neighbors)
    dst = idx.ravel() # flatten the index
    edge_index = torch.from_numpy(np.stack([src, dst])).long()
    # k-NN is not symmetric: this adds the missing reverse edge
    # wherever only one direction exists
    return to_undirected(edge_index)


def node_features(pos, sdf, normals, aoa, u_inf):
    """
    Raw (unnormalised) model inputs in COLS order, shape (N, 7).

    aoa is in radians, as AirfRANS stores it. AirfRANS sets the angle of
    attack through the inflow direction, not by rotating the airfoil, so the
    same mesh with a different (aoa, u_inf) is a valid input.
    """
    sdf = np.asarray(sdf).reshape(-1, 1)
    inlet = np.array([np.cos(aoa), np.sin(aoa)]) * u_inf * np.ones((len(sdf), 2))
    return np.concatenate([pos, inlet, sdf, normals], axis=-1)


def wall_shear_target(s):
    """
    af.Simulation -> (N, 2) float32 training target for the wall-shear output:
    the CFD kinematic wall shear (tau_x, tau_y) / (0.5 U^2) / CF_SCALE on
    surface nodes, 0 elsewhere.

    The shear is AirfRANS's own (`wallshearstress(reference=True)`: velocity
    Jacobian on the CFD mesh, molecular viscosity), the same quantity its
    force_coefficient integrates for Cd_v, so a perfect prediction gives
    exactly the CFD friction drag (afrans.forces.viscous_coefficients).
    Costs ~0.4 s per simulation (the Jacobian over the whole mesh), which is
    why it is only computed when asked for and then kept in the graph cache.

    Both components, not the magnitude: ~10% of surface points have shear
    against the flow (around stagnation and in separated regions), and the
    sign matters for the integral.
    """
    q = 0.5 * float(s.inlet_velocity) ** 2
    return (s.wallshearstress(reference=True) / (q * CF_SCALE)).astype(np.float32)


def build_graph(name, normaliser, k=8, graph="knn", wall_shear=False):
    """
    One simulation -> one PyG Data object, fully in normalised space.

    Bare connectivity only: edge_index and nothing else on the edges
    (no edge_attr such as relative position or distance).

    wall_shear: also attach data.wss, the wall-shear target (wall_shear_target).
    """
    import airfrans as af  # only needed with the raw dataset, not for serving

    s = af.Simulation(root=str(DATA_ROOT), name=name)
    features = node_features(s.position, s.sdf, s.normals,
                             s.angle_of_attack, s.inlet_velocity)

    sim = np.concatenate([features,
                          s.velocity, s.pressure, s.nu_t,
                          s.surface.reshape(-1, 1)], axis=-1)

    pos = sim[:, POS]
    if graph == "knn":
        edge_index = knn_edges(pos, k)
    elif graph == "mesh":
        edge_index = mesh_edges(s)
    else:
        raise ValueError(f"graph must be 'knn' or 'mesh', got {graph!r}")

    x = normaliser.transform_feature(sim[:, FEATURES]).astype(np.float32)
    y = normaliser.transform_target(sim[:, TARGETS]).astype(np.float32)

    data = Data(
        x = torch.from_numpy(x),
        edge_index = edge_index,
        y=torch.from_numpy(y),
        pos = torch.from_numpy(pos.astype(np.float32)),
        surface = torch.from_numpy(sim[:, SURFACE] >0.5)
    )
    if wall_shear:
        data.wss = torch.from_numpy(wall_shear_target(s))
    return data

def surface_feature_stats(names, normaliser, max_sims=50):
    """
    Mean and std of the normalised node features over surface points only,
    from up to max_sims of the given simulations (evenly spaced). Used to
    scale the GNN's surface-shape encoder; reads no edges, so it is fast.
    """
    import airfrans as af

    step = max(1, len(names) // max_sims)
    rows = []
    for name in names[::step][:max_sims]:
        s = af.Simulation(root=str(DATA_ROOT), name=name)
        surf = s.surface.reshape(-1).astype(bool)
        f = node_features(s.position, s.sdf, s.normals, s.angle_of_attack, s.inlet_velocity)
        rows.append(normaliser.transform_feature(f[surf]))
    rows = np.concatenate(rows)
    return rows.mean(axis=0), rows.std(axis=0) + 1e-8


class AirfRANSGraphDataset(torch.utils.data.Dataset):
    """
    cache_dir: optional folder for built graphs. Without it every sim is
    re-read from the dataset and its k-NN graph rebuilt (~0.4 s alone) every
    epoch; with it, that becomes one file read from epoch 2 on. ~20 MB per simulation (edges stored
    as int32), so ~16 GB for the 720 training sims: fine on a Colab local
    disk, too big for Google Drive. The cache is only valid for the
    normaliser and graph settings it was built with, so its folder name
    should encode them (train_gnn.py does).

    wall_shear: graphs carry data.wss (the wall-shear target). A cached graph
    built without it is rebuilt once and saved again with it, so one cache
    folder serves runs with and without the shear output.
    """

    def __init__(self, names, normaliser, k=8, graph="knn", cache_dir=None, wall_shear=False):
        self.names = names
        self.normaliser = normaliser
        self.k = k
        self.graph = graph
        self.wall_shear = wall_shear
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        def build():
            return build_graph(self.names[i], self.normaliser, self.k, self.graph,
                               wall_shear=self.wall_shear)

        if self.cache_dir is None:
            return build()
        path = self.cache_dir / f"{self.names[i]}.pt"
        if path.exists():
            d = torch.load(path, weights_only=True)
            if not self.wall_shear or "wss" in d:
                data = Data(x=d["x"], edge_index=d["edge_index"].long(), y=d["y"],
                            pos=d["pos"], surface=d["surface"])
                if self.wall_shear:
                    data.wss = d["wss"]
                return data
        data = build()
        saved = {"x": data.x, "edge_index": data.edge_index.int(), "y": data.y,
                 "pos": data.pos, "surface": data.surface}
        if self.wall_shear:
            saved["wss"] = data.wss
        tmp = path.with_suffix(".tmp")  # atomic: a killed run never leaves half a file
        torch.save(saved, tmp)
        tmp.replace(path)
        return data
