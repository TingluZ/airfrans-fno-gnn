import pytest
import torch
from torch_geometric.data import Batch, Data

from afrans.config import N_TARGETS
from afrans.engine import gnn_forward, gnn_loss, gnn_step_loss
from afrans.graph_dataset import knn_edges
from afrans.models.gnn import GNN


def _sim(seed, n=200, n_surf=20):
    """a tiny random 'simulation' whose first n_surf nodes are the surface"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 7, generator=g)
    pos = x[:, :2]
    surface = torch.arange(n) < n_surf
    return Data(x=x, edge_index=knn_edges(pos.numpy(), k=4), y=torch.randn(n, N_TARGETS, generator=g),
                surface=surface, pos=pos)


def test_global_context_model_needs_the_surface_mask():
    model = GNN(8, 2, global_context=4)
    d = _sim(0)
    with pytest.raises(ValueError, match="surface"):
        model(d.x, d.edge_index)


def test_batched_graphs_get_their_own_context():
    """Two simulations in one mini-batch must each be pooled over their own
    surface only: the batched prediction equals each graph run alone."""
    torch.manual_seed(0)
    model = GNN(8, 2, global_context=4).eval()
    a, b = _sim(1), _sim(2)
    batch = Batch.from_data_list([a, b])
    with torch.no_grad():
        both = gnn_forward(model, batch)
        alone = torch.cat([model(d.x, d.edge_index, surface=d.surface) for d in (a, b)])
    torch.testing.assert_close(both, alone)


def test_context_lets_a_node_see_the_shape_beyond_its_receptive_field():
    """The reason the context exists: change only the surface points, and a
    node far outside the 2-layer neighbourhood of every surface node must
    change its prediction. Without the context it cannot."""
    n = 50
    x = torch.randn(n, 7, generator=torch.Generator().manual_seed(3))
    x[:, 0], x[:, 1] = torch.linspace(0, 1, n), 0.0  # points on a line: a chain graph
    edge_index = knn_edges(x[:, :2].numpy(), k=2)
    surface = torch.arange(n) < 3  # "airfoil" at one end, node n-1 is ~45 hops away
    moved = x.clone()
    moved[surface, 5] += 0.5  # change only the surface normals

    with torch.no_grad():
        for global_context, should_change in ((0, False), (4, True)):
            torch.manual_seed(0)
            model = GNN(8, 2, global_context=global_context).eval()
            y0 = model(x, edge_index, surface=surface)[-1]
            y1 = model(moved, edge_index, surface=surface)[-1]
            assert (not torch.allclose(y0, y1)) == should_change


def test_surface_weight_adds_the_surface_mse():
    d = _sim(4)
    out = torch.zeros_like(d.y)
    plain = gnn_loss(out, d)
    weighted = gnn_loss(out, d, surface_weight=2.0)
    expected = plain + 2.0 * (d.y[d.surface] ** 2).mean()
    torch.testing.assert_close(weighted, expected)


def test_no_slip_penalty_targets_physical_zero_not_normalised_zero():
    """In normalised units the wall's zero velocity is -mean/std (about
    (-1.4, -0.3) with the AirfRANS normaliser), not 0. The earlier penalty
    pushed outputs to 0, i.e. to the dataset's mean velocity (~43 m/s).
    A prediction equal to the target must cost nothing extra."""
    d = _sim(5)
    d.y[d.surface, 0:2] = torch.tensor([-1.43, -0.32])
    out = d.y.clone()
    assert gnn_loss(out, d, no_slip_weight=10.0).item() == 0.0


def test_encoder_standardises_its_inputs_and_keeps_the_stats_in_the_checkpoint():
    """On the surface the normalised normals are ~+-20 and y ~+-0.3; the
    encoder must rescale them with the stats it is given, and those stats
    must survive a state_dict round trip (inference only loads the dict)."""
    model = GNN(8, 2, global_context=4)
    mean, std = torch.tensor([0.1, 0.2, 0.0, 0.0]), torch.tensor([0.5, 0.1, 12.0, 12.0])
    model.encoder.set_input_stats(mean, std)
    fresh = GNN(8, 2, global_context=4)
    fresh.load_state_dict(model.state_dict())
    torch.testing.assert_close(fresh.encoder.in_mean, mean)
    torch.testing.assert_close(fresh.encoder.in_std, std)

    d = _sim(6)
    d.x[d.surface, 5:7] *= 20.0  # normals at their real surface scale
    seen = []
    fresh.encoder.mlp[0].register_forward_hook(lambda m, i, o: seen.append(i[0]))
    fresh.encoder(d.x, d.surface, torch.zeros(len(d.x), dtype=torch.long))
    assert seen[0][:, 2:].abs().max() < 10  # the +-20 normals were divided by 12


def test_context_is_layer_normed():
    torch.manual_seed(0)
    model = GNN(8, 2, global_context=4).eval()
    d = _sim(7)
    with torch.no_grad():
        ctx = model.encoder(d.x * 30, d.surface, torch.zeros(len(d.x), dtype=torch.long))
    torch.testing.assert_close(ctx.mean(-1), torch.zeros(1), atol=1e-5, rtol=0)
    torch.testing.assert_close(ctx.std(-1, unbiased=False), torch.ones(1), atol=1e-3, rtol=0)


def test_shear_output_is_extra_and_off_by_default():
    """The shear channels are added on top of the 4 fields: callers that only
    want fields (inference, serving) get (N, 4) whatever the model."""
    d = _sim(6)
    plain, shear_model = GNN(8, 2), GNN(8, 2, wall_shear=True)
    assert plain(d.x, d.edge_index).shape == (len(d.x), N_TARGETS)
    assert shear_model(d.x, d.edge_index).shape == (len(d.x), N_TARGETS)
    fields, shear = shear_model(d.x, d.edge_index, return_shear=True)
    assert fields.shape == (len(d.x), N_TARGETS) and shear.shape == (len(d.x), 2)
    with pytest.raises(ValueError, match="wall-shear"):
        plain(d.x, d.edge_index, return_shear=True)


def test_wall_shear_loss_counts_surface_nodes_only():
    d = _sim(7)
    d.wss = torch.randn(len(d.x), 2)
    out, shear = d.y.clone(), torch.zeros(len(d.x), 2)
    shear[~d.surface] = 100.0   # off-surface shear is meaningless and must cost nothing
    loss = gnn_loss(out, d, shear=shear, wall_shear_weight=0.5)
    torch.testing.assert_close(loss, 0.5 * (d.wss[d.surface] ** 2).mean())
    with pytest.raises(ValueError, match="shear output"):
        gnn_loss(out, d, wall_shear_weight=0.5)


def test_shear_head_trains():
    """a few optimiser steps on one graph lower the shear loss: gradients reach it"""
    torch.manual_seed(0)
    d = _sim(8)
    d.wss = torch.randn(len(d.x), 2)
    d.batch = torch.zeros(len(d.x), dtype=torch.long)
    model = GNN(16, 2, wall_shear=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = gnn_step_loss(model, d, wall_shear_weight=1.0)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0]


def test_drag_term_per_graph_and_gradient_on_the_surface_only():
    """Cd is summed per graph in a batch, and its gradient reaches only nodes with drag weight"""
    import numpy as np

    from afrans.engine import DragTerm
    from afrans.normalise import Normaliser

    norm = Normaliser()
    norm.fit_from_stats(np.zeros(7), np.ones(7), np.zeros(4), np.ones(4))
    graphs = []
    for seed in (10, 11):
        d = _sim(seed)
        d.x[:, 2:4] = torch.tensor([40.0, 0.0])      # inflow along x, 40 m/s
        d.wss = torch.randn(len(d.x), 2)
        d.cd_w = torch.zeros(len(d.x), 2)
        d.cd_w[d.surface] = torch.rand(int(d.surface.sum()), 2)
        graphs.append(d)
    batch = Batch.from_data_list(graphs)
    out = batch.y.clone().requires_grad_(True)
    shear = batch.wss.clone().requires_grad_(True)
    drag = DragTerm(norm)
    cd_pred, cd_true = drag(out, shear, batch)
    assert cd_pred.shape == (2,)
    for i, d in enumerate(graphs):   # each graph's own sum
        alone, _ = drag(d.y, d.wss, d)
        torch.testing.assert_close(cd_pred[i], alone[0])
    torch.testing.assert_close(cd_pred, cd_true)
    (cd_pred.sum() * 1.0).backward()
    surf = batch.surface
    assert (out.grad[~surf] == 0).all() and (out.grad[surf, 2] != 0).all()
    assert (out.grad[:, [0, 1, 3]] == 0).all()        # only pressure enters drag


def test_cd_loss_needs_the_shear_output():
    d = _sim(12)
    with pytest.raises(ValueError, match="DragTerm"):
        gnn_step_loss(GNN(8, 2), d, cd_weight=1.0)


def test_lift_term_uses_the_lift_weights_and_direction():
    """with the inflow along x, lift is the y component: only shear_y enters the friction part"""
    import numpy as np

    from afrans.engine import DragTerm
    from afrans.normalise import Normaliser

    norm = Normaliser()
    norm.fit_from_stats(np.zeros(7), np.ones(7), np.zeros(4), np.ones(4))
    d = _sim(13)
    d.x[:, 2:4] = torch.tensor([40.0, 0.0])
    d.wss = torch.randn(len(d.x), 2)
    d.cd_w = torch.zeros(len(d.x), 2)
    d.cl_w = torch.zeros(len(d.x), 2)
    d.cl_w[d.surface] = torch.rand(int(d.surface.sum()), 2)
    shear = d.wss.clone().requires_grad_(True)
    cl, _ = DragTerm(norm, lift=True)(d.y, shear, d)
    cl.sum().backward()
    assert (shear.grad[:, 0] == 0).all() and (shear.grad[d.surface, 1] != 0).all()
    with pytest.raises(ValueError, match="lift"):
        gnn_step_loss(GNN(8, 2), d, cl_weight=1.0)


def test_resume_continues_a_cut_off_run(tmp_path, monkeypatch):
    """2 epochs, then 'disconnect'; --resume runs epochs 2-3 only and ends where an uncut
    4-epoch run ends"""
    from torch_geometric.loader import DataLoader

    import afrans.engine as engine
    from afrans.config import TrainConfig

    monkeypatch.setattr(engine, "CKPT_DIR", tmp_path)
    data = [_sim(s) for s in (20, 21, 22)]

    def run(epochs, resume=False, tag="cut"):
        torch.manual_seed(0)
        cfg = TrainConfig(model="gnn", hidden_channels=8, epochs=epochs, tag=tag)
        model = GNN(7, 8)
        hist, _ = engine.fit_gnn(model, DataLoader(data, batch_size=1, shuffle=True),
                                 DataLoader(data, batch_size=1), cfg, verbose=False, resume=resume)
        return hist, model

    run(2)   # stands in for a 4-epoch run cut off after epoch 1
    hist, model = run(4, resume=True)
    full_hist, full_model = run(4, tag="full")
    assert len(hist["val"]) == 4
    assert hist["val"] == pytest.approx(full_hist["val"], rel=1e-5)
    for a, b in zip(model.parameters(), full_model.parameters()):
        torch.testing.assert_close(a, b)


def test_resume_refuses_a_run_with_other_settings(tmp_path, monkeypatch):
    from torch_geometric.loader import DataLoader

    import afrans.engine as engine
    from afrans.config import TrainConfig

    monkeypatch.setattr(engine, "CKPT_DIR", tmp_path)
    data = [_sim(23)]
    cfg = TrainConfig(model="gnn", hidden_channels=8, epochs=1, tag="x")
    engine.fit_gnn(GNN(7, 8), DataLoader(data), DataLoader(data), cfg, verbose=False)
    state = torch.load(tmp_path / f"{cfg.run_name()}.last.pt", weights_only=False)
    state["train_cfg"]["lr"] = 0.5
    torch.save(state, tmp_path / f"{cfg.run_name()}.last.pt")
    with pytest.raises(ValueError, match="lr"):
        engine.fit_gnn(GNN(7, 8), DataLoader(data), DataLoader(data), cfg, verbose=False, resume=True)
