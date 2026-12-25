"""
GraphSAGE on the mesh points: stacked PyG SAGEConv layers, bare connectivity
(no edge features), with an optional global airfoil-shape context.

Why the context exists (global_context > 0)
-------------------------------------------
AirfRANS meshes are extremely dense at the wall: ~29% of points lie within
0.001 chord of it. On that k-NN graph, 4 SAGE layers let a surface node see
only ~1e-4 chord around itself, so it cannot know the airfoil's camber or
thickness. But surface pressure, and so lift, is set by the whole shape
(pressure is elliptic: every point "feels" the entire body). Without the
context the model can only guess the pressure from the local position and
normal, and lift on cambered foils comes out far too low.

The context is a small PointNet-style encoder: an MLP applied to each
surface point's (x, y, nx, ny), then mean- and max-pooled over that
airfoil's surface points. Pooling makes it independent of point order and
count; mean captures the overall shape, max the extremes (e.g. thickness).
The pooled vector is appended to every node's input features, so all
nodes of one simulation receive the same description of their airfoil.

Two scalings keep the context usable (both found by diagnosing the first
ablation, where the context made Cl worse):
- Encoder inputs. The normaliser was fit over all mesh points, and normals
  are 0 off the surface, so on the surface nx, ny arrive at about +-20
  while y (camber, thickness) spans about 0.5. The first layer then saw
  almost only the normals. The encoder standardises its inputs with
  surface-point statistics (in_mean, in_std: buffers, so they are saved in
  the checkpoint). Set them before training with set_input_stats.
- The pooled vector. Unscaled, it was ~6x the node features' norm and
  carried ~80% of the first SAGE layer's input. A LayerNorm brings it to
  unit scale per dimension, like the normalised node features.

Why the optional wall-shear output exists (wall_shear=True)
-----------------------------------------------------------
Friction drag is the integral of the wall shear stress. Without this output
it has to come from the velocity gradient at the wall: the predicted velocity
of the first points off the wall (~2e-6 chord away) divided by that distance.
The wall velocity should be zero and a tiny error in it becomes a large,
sign-unstable shear error, which is why the field-integrated Cd_v was
unusable. With wall_shear=True the last layer predicts two more channels,
the skin-friction vector (tau_x, tau_y) / (0.5 U^2) / CF_SCALE, supervised
on surface nodes only; friction drag then integrates that directly.

It is the last SAGEConv widened by 2 rather than a separate head: shear at a
wall node is set by the velocity of its neighbours just off the wall, which
is exactly what that layer aggregates. The forward pass returns only the 4
field channels unless asked (return_shear=True), so code that only wants the
fields (inference, serving, export) works unchanged.
"""

import torch
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import scatter

from afrans.config import N_FEATURES, N_SHEAR, N_TARGETS

# columns of the node features that describe the shape: x, y, nx, ny
# (u_xin, u_yin and distance are left out: the inflow is already on every
# node, and distance is 0 on every surface point)
SHAPE_COLS = [0, 1, 5, 6]


class SurfaceEncoder(torch.nn.Module):
    """surface points of each graph -> one (2 * dim) vector per graph"""

    def __init__(self, dim):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(len(SHAPE_COLS), dim),
            torch.nn.ReLU(),
            torch.nn.Linear(dim, dim),
        )
        self.norm = torch.nn.LayerNorm(2 * dim)
        # identity until set_input_stats is called
        self.register_buffer("in_mean", torch.zeros(len(SHAPE_COLS)))
        self.register_buffer("in_std", torch.ones(len(SHAPE_COLS)))

    def set_input_stats(self, mean, std):
        """mean, std of the (normalised) SHAPE_COLS over surface points"""
        self.in_mean.copy_(torch.as_tensor(mean, dtype=self.in_mean.dtype))
        self.in_std.copy_(torch.as_tensor(std, dtype=self.in_std.dtype))

    def forward(self, x, surface, batch):
        n_graphs = int(batch.max()) + 1
        inp = (x[surface][:, SHAPE_COLS] - self.in_mean) / self.in_std
        h = self.mlp(inp)
        b = batch[surface]
        mean = scatter(h, b, dim=0, dim_size=n_graphs, reduce="mean")
        mx = scatter(h, b, dim=0, dim_size=n_graphs, reduce="max")
        return self.norm(torch.cat([mean, mx], dim=-1))


class GNN(torch.nn.Module):
    def __init__(self, hidden_channels, n_layers, global_context=0, wall_shear=False, n_features=N_FEATURES):
        """n_features: node inputs; N_FEATURES + 1 with the potential-flow Cp (panel_pressure)"""
        super().__init__()
        self.encoder = SurfaceEncoder(global_context) if global_context else None
        self.wall_shear = wall_shear
        n_in = n_features + 2 * global_context
        n_out = N_TARGETS + (N_SHEAR if wall_shear else 0)
        dims = [n_in] + [hidden_channels] * (n_layers - 1) + [n_out]
        self.convs = torch.nn.ModuleList(
            SAGEConv(dims[i], dims[i+1]) for i in range(n_layers)
        )

    def forward(self, x, edge_index, surface=None, batch=None, return_shear=False):
        """
        surface: (N,) bool, which nodes lie on the airfoil -- needed only with
        the global context. batch: (N,) graph id per node when several
        simulations share one mini-batch (PyG's batch.batch); None = one graph.

        Returns the (N, 4) normalised fields; with return_shear=True, the
        tuple (fields, (N, 2) shear), shear meaningful on surface nodes only.
        """
        if return_shear and not self.wall_shear:
            raise ValueError("this model has no wall-shear output (wall_shear_weight was 0)")
        if self.encoder is not None:
            if surface is None:
                raise ValueError("this model has a global context: pass surface=")
            if batch is None:
                batch = torch.zeros(len(x), dtype=torch.long, device=x.device)
            x = torch.cat([x, self.encoder(x, surface, batch)[batch]], dim=-1)
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = torch.relu(x)
        if return_shear:
            return x[:, :N_TARGETS], x[:, N_TARGETS:]
        return x[:, :N_TARGETS]


def build_gnn(train_cfg):
    return GNN(train_cfg.hidden_channels, train_cfg.n_layers,
               train_cfg.global_context, wall_shear=train_cfg.wall_shear_weight > 0,
               n_features=N_FEATURES + (1 if train_cfg.panel_pressure else 0))
