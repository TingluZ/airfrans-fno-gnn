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

from afrans.config import CF_SCALE, DATA_ROOT, FEATURES, POS, SURFACE, TARGETS, U_REF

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


def inviscid_cp(s):
    """
    af.Simulation -> (N,) float32 potential-flow pressure coefficient at every
    mesh point, from a panel method on the airfoil's own outline
    (afrans.panel). ~15 s per simulation (1e3 panels x 1.8e5 points), so it
    is computed once and kept in the graph cache.
    """
    from afrans.panel import order_polyline, solve

    segments = np.asarray(s.airfoil.lines).reshape(-1, 3)[:, 1:]   # VTK lines: [2, a, b] per segment
    outline = s.airfoil_position[order_polyline(s.airfoil_position, segments)]
    return solve(outline, float(s.angle_of_attack)).cp(s.position).astype(np.float32)


def build_graph(name, normaliser, k=8, graph="knn", wall_shear=False, panel=False, drag=False,
                lift=False):
    """
    One simulation -> one PyG Data object, fully in normalised space.

    Bare connectivity only: edge_index and nothing else on the edges
    (no edge_attr such as relative position or distance).

    wall_shear: also attach data.wss, the wall-shear target (wall_shear_target).
    panel: also attach data.cp_inv (N, 1), the potential-flow Cp, and
    data.p_inv (N, 1), the same as kinematic pressure (0.5 U^2 Cp). x and y
    are left as they are; panel_inputs() turns them into the model's inputs
    and the pressure-correction target, so one cache serves both kinds of run.
    drag: also attach data.cd_w (N, 2), the per-node drag weights
    (afrans.forces.drag_weights) the Cd loss integrates with.
    lift: also attach data.cl_w (N, 2), the same for lift (the Cl loss).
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
    for key, value in graph_extras(s, wall_shear, panel, drag, lift).items():
        data[key] = value
    return data


def load_extras(name, wall_shear=False, panel=False, drag=False, lift=False):
    """graph_extras for a simulation by name, read from the raw dataset"""
    import airfrans as af

    return graph_extras(af.Simulation(root=str(DATA_ROOT), name=name), wall_shear, panel, drag,
                        lift)


def graph_extras(s, wall_shear=False, panel=False, drag=False, lift=False):
    """
    af.Simulation -> {name: tensor} of the per-node extras build_graph attaches
    (wss; cp_inv and p_inv; cd_w). Separate so a cached graph can gain only
    the extras it lacks without redoing the rest (GraphDataset._load).
    """
    out = {}
    if wall_shear:
        out["wss"] = torch.from_numpy(wall_shear_target(s))
    if panel:
        cp = inviscid_cp(s).reshape(-1, 1)
        out["cp_inv"] = torch.from_numpy(cp)
        out["p_inv"] = torch.from_numpy((0.5 * float(s.inlet_velocity) ** 2 * cp).astype(np.float32))
    if drag:
        from afrans.forces import drag_weights

        out["cd_w"] = torch.from_numpy(drag_weights(s))
    if lift:
        from afrans.forces import drag_weights

        out["cl_w"] = torch.from_numpy(drag_weights(s, lift=True))
    return out


PRESSURE = 2   # pressure's column in the targets (vx, vy, p, nu_t)


def panel_inputs(data, normaliser):
    """
    A graph built with panel=True -> the same graph as a panel-pressure model
    sees it:

    - x gains one column, the potential-flow Cp (already dimensionless and
      O(1), so not normalised further). Every node then knows what the
      inviscid flow would do there, including far from the airfoil where
      the k-NN receptive field cannot reach the shape.
    - the pressure target becomes the correction p - p_inv, in the same
      normalised units as before: (p - p_inv - mean) / std
      = y_p - p_inv / std. The large inviscid part, and with it most of the
      front/back cancellation that makes pressure drag so fragile, is then
      exact, and the GNN learns the viscous part (boundary-layer
      displacement, wake, separation).

    To get a pressure back: normaliser.inverse_target(out)[:, PRESSURE] + p_inv.
    """
    data = data.clone()
    data.x = torch.cat([data.x, data.cp_inv], dim=1)
    data.y = data.y.clone()
    data.y[:, PRESSURE] -= data.p_inv[:, 0] / float(normaliser.target_std[PRESSURE])
    return data


def inflow_speed(x, normaliser):
    """normalised node features of one graph -> its inflow speed U (m/s), from the inlet-velocity columns"""
    inlet = x[0, 2:4].double() * torch.as_tensor(normaliser.feature_std[2:4]) \
        + torch.as_tensor(normaliser.feature_mean[2:4])
    return float(torch.linalg.vector_norm(inlet))


def speed_factors(u_inf):
    """
    (4,) factors that turn one case's physical targets (vx, vy, p, nu_t) into
    what they would be at the reference inflow U_REF: velocity and eddy
    viscosity scale with U, kinematic pressure with U^2 (Cp is the same).
    """
    r = U_REF / float(u_inf)
    return np.array([r, r, r * r, r])


def freestream_scale(data, normaliser):
    """
    Graph -> the same graph with its targets rescaled to the reference inflow
    (freestream_units). Why: kinematic pressure grows with U^2, so with one
    global normaliser a 35 m/s case has pressures ~6x smaller than an 85 m/s
    one and weighs (35/85)^4 ~ 3% as much in the squared error; its Cd, which
    divides by its own 0.5 U^2, then comes out ~6x worse (the panel-pressure
    pilot: Cd MAE 0.029 below 45 m/s, 0.006 above). Rescaled, two cases with
    the same Cp field have the same pressure target, whatever their speed.

    Works on the targets as they are (after panel_inputs, the pressure is
    p - p_inv, which scales the same way). To get physical units back:
    normaliser.inverse_target(out) / speed_factors(U).
    """
    data = data.clone()
    f = torch.as_tensor(speed_factors(inflow_speed(data.x, normaliser)), dtype=torch.float64)
    mean = torch.as_tensor(normaliser.target_mean)
    std = torch.as_tensor(normaliser.target_std)
    phys = data.y.double() * std + mean
    data.y = ((phys * f - mean) / std).float()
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

    wall_shear: graphs carry data.wss (the wall-shear target).
    panel: graphs carry the potential-flow pressure and are returned through
    panel_inputs (extra input column, pressure-correction target).
    freestream: targets rescaled to the reference inflow (freestream_scale);
    nothing extra is cached, it is a transformation of what is.
    drag: graphs carry data.cd_w, the drag weights for the Cd loss.
    lift: graphs carry data.cl_w, the lift weights for the Cl loss.
    A cached graph missing an extra that is asked for is rebuilt once and
    saved again with everything it had plus the new extra, so one cache
    folder serves every kind of run.
    """

    def __init__(self, names, normaliser, k=8, graph="knn", cache_dir=None, wall_shear=False,
                 panel=False, freestream=False, drag=False, lift=False):
        self.names = names
        self.normaliser = normaliser
        self.k = k
        self.graph = graph
        self.wall_shear = wall_shear
        self.panel = panel
        self.freestream = freestream
        self.drag, self.lift = drag, lift
        self.extras = ((["wss"] if wall_shear else []) + (["cp_inv", "p_inv"] if panel else [])
                       + (["cd_w"] if drag else []) + (["cl_w"] if lift else []))
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        data = self._load(i)
        if self.panel:
            data = panel_inputs(data, self.normaliser)
        if self.freestream:
            data = freestream_scale(data, self.normaliser)
        return data

    def _load(self, i):
        def build():
            return build_graph(self.names[i], self.normaliser, self.k, self.graph,
                               wall_shear=self.wall_shear, panel=self.panel, drag=self.drag,
                               lift=self.lift)

        if self.cache_dir is None:
            return build()
        path = self.cache_dir / f"{self.names[i]}.pt"
        old = torch.load(path, weights_only=True) if path.exists() else {}
        missing = [e for e in self.extras if e not in old]
        if old and missing:
            # The graph itself is cached: compute only the extras it lacks (e.g. the
            # drag weights, ~1 s) rather than rebuilding the k-NN graph, the wall
            # shear and the panel solution (~30 s or more a sim).
            old.update(load_extras(self.names[i], wall_shear="wss" in missing,
                                   panel="cp_inv" in missing or "p_inv" in missing,
                                   drag="cd_w" in missing, lift="cl_w" in missing))
            tmp = path.with_suffix(".tmp")
            torch.save(old, tmp)
            tmp.replace(path)
        if old:
            data = Data(x=old["x"], edge_index=old["edge_index"].long(), y=old["y"],
                        pos=old["pos"], surface=old["surface"])
            for e in self.extras:
                data[e] = old[e]
            return data
        data = build()
        saved = {**old, "x": data.x, "edge_index": data.edge_index.int(), "y": data.y,
                 "pos": data.pos, "surface": data.surface}
        saved.update({e: data[e] for e in self.extras})   # keep extras other runs added
        tmp = path.with_suffix(".tmp")  # atomic: a killed run never leaves half a file
        torch.save(saved, tmp)
        tmp.replace(path)
        return data
