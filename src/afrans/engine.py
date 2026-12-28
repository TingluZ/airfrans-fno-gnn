"""
Train/val loop and checkpointing for a single model + config pair
"""

import time

import torch
from torch_geometric.utils import scatter

from afrans.config import CD_SCALE, CF_SCALE, CKPT_DIR, CL_SCALE, U_REF

PRESSURE = 2   # pressure's column in the targets

def resolve_device(train_cfg):
    if train_cfg.device != "auto":
        return torch.device(train_cfg.device)
    if torch.backends.mps.is_available():
        return torch.device("mps") # Apple GPU
    if torch.cuda.is_available():
        return torch.device("cuda") # NVIDIA GPU
    return torch.device("cpu")

def clip_grad_norm_(parameters, max_norm):
    """
    torch.nn.utils.clip_grad_norm_ calls torch.linalg.vector_norm
    directly on each gradient, which MPS doesn't support for complex
    dtypes (the FNO's spectral conv weights are complex64) 
    Works fine on CPU, MPS is the gap. Taking .abs() first sidesteps
    it and gives the identical L2 norm, since |a+bi|^2 = a^2+b^2 is 
    exactly what the norm needs.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    norms = [torch.linalg.vector_norm(g.abs() if torch.is_complex(g) else g) for g in grads]
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for g in grads:
             g.mul_(clip_coef)

    return total_norm

def weighted_mse(pred, target, weight):
    """
    weight: (H, W) mean 1.0
    Broadcasts agains (B, C, H, W) without reshape
    """
    return (((pred-target) ** 2) * weight).mean()

def gnn_loss(out, batch, no_slip_weight=0.0, surface_weight=0.0, shear=None, wall_shear_weight=0.0):
    """
    MSE over all points, plus optional extra terms on the surface points.

    surface_weight: loss = MSE(all points) + surface_weight * MSE(surface points),
    all four channels. Surface points are ~0.6% of the mesh, so in the plain
    MSE they carry ~0.6% of the gradient even though lift and drag are
    integrated over them alone; surface_weight=1 gives them as much weight as
    the whole rest of the field (the split AirfRANS's own baselines train with).

    no_slip_weight: an extra penalty on surface velocity only. Kept for
    comparison with the earlier experiment. Note the model works in
    normalised units, where the wall's physical zero velocity is
    -mean/std, not 0 -- the target batch.y already holds that value.

    wall_shear_weight: + w * MSE(shear, batch.wss) over surface points, where
    shear is the model's wall-shear output (return_shear=True). Both are in
    units of CF_SCALE, so the term is O(1) like the field MSEs.
    """
    loss = torch.nn.functional.mse_loss(out, batch.y)
    if surface_weight or no_slip_weight or wall_shear_weight:
        s = batch.surface
    if surface_weight:
        loss = loss + surface_weight * torch.nn.functional.mse_loss(out[s], batch.y[s])
    if no_slip_weight:
        no_slip = ((out[s, 0:2] - batch.y[s, 0:2]) ** 2).mean()
        loss = loss + no_slip_weight * no_slip
    if wall_shear_weight:
        if shear is None:
            raise ValueError("wall_shear_weight > 0 needs the model's shear output")
        loss = loss + wall_shear_weight * torch.nn.functional.mse_loss(shear[s], batch.wss[s])
    return loss


class DragTerm:
    """
    Cd of every graph in a batch, from the model's outputs and from the CFD,
    differentiably: the loss term of step 4 (TrainConfig.cd_weight).

    Drag is a weighted sum over surface nodes (forces.drag_weights, cached as
    batch.cd_w): w_p * p + w_v * (tau . d). So the model's normalised
    pressure output is turned back into kinematic pressure exactly as
    evaluation does (undo the normaliser; undo the freestream rescaling;
    add the potential-flow pressure back), the shear output into kinematic
    shear, and both are summed per graph. Every step is linear, so the
    gradient of the Cd error reaches every surface node's pressure and shear
    in proportion to how much that node contributes to drag.

    The CFD value goes through the same sum from the targets, so it is the
    dataset's Cd and the comparison has no integration mismatch.

    lift=True gives Cl instead, from batch.cl_w and the lift direction (the
    inflow direction turned 90 degrees anticlockwise). With drag alone the
    model can lower Cd by turning the surface force rather than correcting
    it, which shows up as lift error; constraining both pins the force.
    """

    def __init__(self, normaliser, panel=False, freestream=False, lift=False):
        f64 = torch.float64
        self.f_mean = torch.as_tensor(normaliser.feature_mean[2:4], dtype=f64)
        self.f_std = torch.as_tensor(normaliser.feature_std[2:4], dtype=f64)
        self.p_mean = float(normaliser.target_mean[PRESSURE])
        self.p_std = float(normaliser.target_std[PRESSURE])
        self.panel, self.freestream, self.lift = panel, freestream, lift

    def _cd(self, p_norm, shear, batch):
        dev = p_norm.device
        inlet = batch.x[:, 2:4].double() * self.f_std.to(dev) + self.f_mean.to(dev)   # every node carries it
        u = torch.linalg.vector_norm(inlet, dim=1)
        d = inlet / u[:, None]
        if self.lift:
            d = torch.stack([-d[:, 1], d[:, 0]], dim=1)
        p = p_norm.double() * self.p_std + self.p_mean
        if self.freestream:
            p = p / (U_REF / u) ** 2
        if self.panel:
            p = p + batch.p_inv[:, 0].double()
        tau = shear.double() * CF_SCALE * 0.5 * (u ** 2)[:, None]
        w = (batch.cl_w if self.lift else batch.cd_w).double()
        per_node = w[:, 0] * p + w[:, 1] * (tau * d).sum(1)
        index = batch.batch if getattr(batch, "batch", None) is not None \
            else torch.zeros(len(p), dtype=torch.long, device=dev)
        return scatter(per_node, index, dim=0, reduce="sum")

    def __call__(self, out, shear, batch):
        """-> (Cd predicted, Cd CFD), one value per graph (Cl with lift=True)"""
        return self._cd(out[:, PRESSURE], shear, batch), self._cd(batch.y[:, PRESSURE], batch.wss, batch)


def gnn_forward(model, batch, return_shear=False):
    """one place that knows which batch fields the model takes"""
    return model(batch.x, batch.edge_index, surface=batch.surface, batch=batch.batch,
                 return_shear=return_shear)


def gnn_step_loss(model, batch, no_slip_weight=0.0, surface_weight=0.0, wall_shear_weight=0.0,
                  drag=None, cd_weight=0.0, lift=None, cl_weight=0.0):
    """
    forward + loss for one batch, with the shear output when the loss uses it.
    cd_weight > 0 (needs drag, a DragTerm, and the shear output) adds
    cd_weight * mean(((Cd_pred - Cd_CFD) / CD_SCALE)^2) over the batch's graphs;
    cl_weight > 0 (needs lift, a DragTerm with lift=True) the same for Cl / CL_SCALE.
    """
    if wall_shear_weight:
        out, shear = gnn_forward(model, batch, return_shear=True)
    else:
        out, shear = gnn_forward(model, batch), None
    loss = gnn_loss(out, batch, no_slip_weight, surface_weight, shear, wall_shear_weight)
    if cd_weight:
        if drag is None or shear is None:
            raise ValueError("cd_weight > 0 needs a DragTerm and the wall-shear output")
        cd_pred, cd_true = drag(out, shear, batch)
        loss = loss + cd_weight * (((cd_pred - cd_true) / CD_SCALE) ** 2).mean().float()
    if cl_weight:
        if lift is None or shear is None:
            raise ValueError("cl_weight > 0 needs a lift DragTerm and the wall-shear output")
        cl_pred, cl_true = lift(out, shear, batch)
        loss = loss + cl_weight * (((cl_pred - cl_true) / CL_SCALE) ** 2).mean().float()
    return loss


def train_one_epoch(model, loader, opt, device, weight, grad_clip=0.0):
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = weighted_mse(model(x), y, weight)
        loss.backward()
        if grad_clip:
            clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / n

def train_one_epoch_gnn(model, loader, opt, device, grad_clip=0.0, no_slip_weight=0.0,
                        surface_weight=0.0, wall_shear_weight=0.0, drag=None, cd_weight=0.0,
                        lift=None, cl_weight=0.0):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        opt.zero_grad()
        loss = gnn_step_loss(model, batch, no_slip_weight, surface_weight, wall_shear_weight,
                             drag, cd_weight, lift, cl_weight)
        loss.backward()
        if grad_clip:
            clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        total += loss.item() * batch.num_graphs
        n += batch.num_graphs

    return total/n


@torch.no_grad()
def validate(model, loader, device, weight):
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = weighted_mse(model(x), y, weight=weight)
        total += loss.item() *x.size(0)
        n += x.size(0)
    return total / n

@torch.no_grad()
def validate_gnn(model, loader, device, surface_weight=0.0, wall_shear_weight=0.0, drag=None,
                 cd_weight=0.0, lift=None, cl_weight=0.0):
    """
    Same objective as training, without the no-slip penalty: with a
    surface weight, checkpoints are then picked on the surface too, not
    only on the far field that dominates the plain MSE; with a wall-shear
    weight, on the shear too.
    """
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        loss = gnn_step_loss(model, batch, surface_weight=surface_weight,
                             wall_shear_weight=wall_shear_weight, drag=drag, cd_weight=cd_weight,
                             lift=lift, cl_weight=cl_weight)
        total += loss.item() * batch.num_graphs
        n += batch.num_graphs
    return total/n

def checkpoint_path(train_cfg, grid_cfg):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    return CKPT_DIR / f"{train_cfg.run_name(grid_cfg)}.pt"

def fit(model, train_loader, val_loader, train_cfg, grid_cfg, weight, verbose=True):
    """
    weight: (H, W) array from cache.get_weight_map
    """
    device = resolve_device(train_cfg)
    model.to(device)
    weight_t = torch.from_numpy(weight).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=train_cfg.lr,
                           weight_decay=train_cfg.weight_decay)
    path = checkpoint_path(train_cfg, grid_cfg)

    history = {"train":[], "val": []}
    best_val = float("inf")

    for epoch in range(train_cfg.epochs):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, opt, device, weight_t, train_cfg.grad_clip)
        val_loss = validate(model, val_loader, device, weight_t)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model":model.state_dict(),
                "optimizer":opt.state_dict(),
                "epoch":epoch,
                "val_loss":val_loss,
                "train_cfg":train_cfg.to_dict(),
                "grid_cfg":grid_cfg.to_dict()
            }, path)

        if verbose:
            dt = time.perf_counter() - t0
            print(f"epoch {epoch:3d} train {train_loss:.5f} val {val_loss:.5f} "
                  f"({dt:.1f}s) {'*' if val_loss == best_val else ''}")

    return history, path

def fit_gnn(model, train_loader, val_loader, train_cfg, verbose=True, drag=None, lift=None,
            resume=False):
    """
    No grid_cfg and weight map, mirrors fit() structure otherwise.
    drag: a DragTerm, needed when train_cfg.cd_weight > 0; lift: one with
    lift=True, needed when train_cfg.cl_weight > 0.

    After every epoch the run's state (model, optimiser, history, best val
    loss, RNG) is saved to <run>.last.pt next to the best checkpoint.
    resume=True continues from that file if it exists, so a run cut off by
    a disconnect loses at most the epoch in progress.
    """
    device = resolve_device(train_cfg)
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=train_cfg.lr,
                           weight_decay=train_cfg.weight_decay)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    path = CKPT_DIR / f"{train_cfg.run_name()}.pt"

    last_path = path.with_suffix(".last.pt")

    history = {"train":[], "val":[]}
    best_val = float("inf")
    start = 0
    if resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        # where and how long it runs may change (a Colab run finished on the Mac); what it learns may not
        free = {"device", "num_workers", "epochs"}
        saved, now = state["train_cfg"], train_cfg.to_dict()
        diff = sorted(k for k in set(saved) | set(now) if k not in free and saved.get(k) != now.get(k))
        if diff:
            raise ValueError(f"{last_path} was saved by a run with different settings: {diff}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best_val, start = state["history"], state["best_val"], state["epoch"] + 1
        torch.set_rng_state(state["rng"])
        if verbose:
            print(f"resuming after epoch {state['epoch']} (best val so far {best_val:.5f})")

    for epoch in range(start, train_cfg.epochs):
        t0 = time.perf_counter()
        # The Cd term starts at epoch cd_start: on an untrained model the drag error is
        # large and noisy, and its gradient would fight the fields before they exist.
        # The loss changes meaning when it starts, so the best checkpoint is picked
        # afresh from then on (otherwise an earlier, lower-but-different loss would win).
        on = epoch >= train_cfg.cd_start
        cd_weight = train_cfg.cd_weight if on else 0.0
        cl_weight = train_cfg.cl_weight if on else 0.0
        if (train_cfg.cd_weight or train_cfg.cl_weight) and epoch == train_cfg.cd_start:
            best_val = float("inf")
        train_loss = train_one_epoch_gnn(model, train_loader, opt, device, train_cfg.grad_clip,
                                         train_cfg.no_slip_weight, train_cfg.surface_weight,
                                         train_cfg.wall_shear_weight, drag, cd_weight,
                                         lift, cl_weight)
        val_loss = validate_gnn(model, val_loader, device, train_cfg.surface_weight,
                                train_cfg.wall_shear_weight, drag, cd_weight, lift, cl_weight)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model":model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch":epoch,
                "val_loss": val_loss,
                "train_cfg": train_cfg.to_dict()
            }, path)

        if verbose:
            dt = time.perf_counter() - t0
            print(f"epoch {epoch:3d} train {train_loss:.5f} val {val_loss:.5f} "
                  f"({dt:.1f}s) {'*' if val_loss == best_val else ''}")

        tmp = last_path.with_suffix(".tmp")   # atomic: a disconnect never leaves half a file
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                    "history": history, "best_val": best_val, "rng": torch.get_rng_state(),
                    "train_cfg": train_cfg.to_dict()}, tmp)
        tmp.replace(last_path)

    return history, path