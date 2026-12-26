"""
GNN inference on arrays: no raw dataset, no airfrans package

What the API in serve/ uses. Training and evaluation keep going through
graph_dataset.build_graph, which reads a Simulation and calls the same
node_features() and knn_edges(), so served and evaluated inputs match.
"""

import numpy as np
import torch

from afrans.config import TrainConfig
from afrans.graph_dataset import PRESSURE, knn_edges, node_features, speed_factors
from afrans.models.gnn import build_gnn
from afrans.normalise import Normaliser
from afrans.panel import solve


def load_gnn(ckpt_path, normaliser_path):
    """
    Checkpoint written by fit_gnn (or the slimmed copy export_serving.py
    writes) + its normaliser -> (model in eval mode, TrainConfig, Normaliser)
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ck["train_cfg"])
    model = build_gnn(cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    norm = Normaliser()
    norm.load(normaliser_path)
    return model, cfg, norm


@torch.no_grad()
def predict(model, normaliser, features, edge_index, surface=None, cp_inv=None, freestream=False):
    """
    Raw (N, 7) node features + (2, E) edge_index -> (N, 4) targets in
    physical units (vx, vy in m/s, kinematic pressure in m^2/s^2, nu_t in m^2/s)

    surface: (N,) bool, needed by models with a global shape context
    cp_inv: (N,) potential-flow Cp at every node, needed by panel-pressure
    models (afrans.panel); its pressure 0.5 U^2 cp_inv is added back.
    freestream: the model was trained with freestream_units; its outputs are
    at the reference inflow and are rescaled to this case's.
    """
    features = np.asarray(features)
    x = normaliser.transform_feature(features).astype(np.float32)
    if cp_inv is not None:
        x = np.concatenate([x, np.asarray(cp_inv, np.float32).reshape(-1, 1)], axis=1)
    if surface is not None:
        surface = torch.from_numpy(np.asarray(surface, bool).reshape(-1))
    out = normaliser.inverse_target(model(torch.from_numpy(x), edge_index, surface=surface).numpy())
    u_inf = float(np.hypot(*features[0, 2:4]))   # inlet velocity columns
    if freestream:
        out = out / speed_factors(u_inf)
    if cp_inv is not None:
        out[:, PRESSURE] += 0.5 * u_inf ** 2 * np.asarray(cp_inv).reshape(-1)
    return out


def predict_case(model, cfg, normaliser, pos, sdf, normals, aoa, u_inf, edge_index=None,
                 surface=None, outline=None):
    """
    One airfoil mesh at a chosen inflow. aoa in radians, u_inf in m/s.

    surface defaults to the points with zero wall distance, which is how
    AirfRANS marks them.

    edge_index depends only on the mesh, not on the inflow, so a caller
    serving many requests for the same airfoil can pass a cached one.

    outline: the airfoil's outline, clockwise from the trailing edge,
    (n, 2) -- needed by panel-pressure models, which run a panel method on
    it first (afrans.panel.order_polyline orders an unordered one).
    """
    if edge_index is None:
        if cfg.graph != "knn":
            raise ValueError(f"only k-NN models can be served from arrays, this one uses graph={cfg.graph!r}")
        edge_index = knn_edges(pos, cfg.k_neighbors)
    if surface is None:
        surface = np.asarray(sdf).reshape(-1) <= 0
    cp_inv = None
    if cfg.panel_pressure:
        if outline is None:
            raise ValueError("this model learns pressure as a correction to a panel method: pass outline=")
        cp_inv = solve(np.asarray(outline, float), float(aoa)).cp(pos)
    features = node_features(pos, sdf, normals, aoa, u_inf)
    return predict(model, normaliser, features, edge_index, surface, cp_inv,
                   freestream=cfg.freestream_units)
