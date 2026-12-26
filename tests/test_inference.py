import numpy as np
import pytest

from afrans.config import TrainConfig
from afrans.graph_dataset import node_features
from afrans.inference import load_gnn, predict_case
from afrans.serving import load_case, load_manifest, make_fixture


def test_node_features_match_airfrans_column_order():
    """x, y, u_xin, u_yin, distance, nx, ny -- the order build_graph and the
    normaliser were built on. A swapped column would silently give garbage."""
    pos = np.array([[0.1, 0.2], [0.3, 0.4]])
    f = node_features(pos, np.array([[0.5], [0.6]]), np.array([[1.0, 0.0], [0.0, 1.0]]),
                      aoa=np.radians(90), u_inf=10.0)
    assert f.shape == (2, 7)
    np.testing.assert_allclose(f[:, 0:2], pos)
    np.testing.assert_allclose(f[:, 2:4], [[0, 10], [0, 10]], atol=1e-12)
    np.testing.assert_allclose(f[:, 4], [0.5, 0.6])
    np.testing.assert_allclose(f[:, 5:7], [[1, 0], [0, 1]])


def test_sdf_shape_does_not_matter():
    """AirfRANS gives sdf as (N, 1); the serving artifacts store it as (N,)."""
    pos, normals = np.zeros((3, 2)), np.zeros((3, 2))
    a = node_features(pos, np.ones((3, 1)), normals, 0.1, 40.0)
    b = node_features(pos, np.ones(3), normals, 0.1, 40.0)
    np.testing.assert_array_equal(a, b)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    return make_fixture(tmp_path_factory.mktemp("artifacts"))


def test_predict_case_shape_and_inflow_dependence(artifacts):
    model, cfg, norm = load_gnn(artifacts / "model.pt", artifacts / "normaliser.npz")
    case = load_case(artifacts / load_manifest(artifacts)[0]["file"])
    args = (model, cfg, norm, case["pos"], case["sdf"], case["normals"])
    a = predict_case(*args, aoa=np.radians(2), u_inf=50.0)
    b = predict_case(*args, aoa=np.radians(10), u_inf=50.0)
    assert a.shape == (len(case["pos"]), 4)
    assert np.isfinite(a).all()
    assert not np.allclose(a, b), "changing the angle of attack must change the prediction"


def test_mesh_graph_model_is_refused_without_edges(artifacts):
    model, _, norm = load_gnn(artifacts / "model.pt", artifacts / "normaliser.npz")
    case = load_case(artifacts / load_manifest(artifacts)[0]["file"])
    with pytest.raises(ValueError, match="k-NN"):
        predict_case(model, TrainConfig(model="gnn", graph="mesh"), norm,
                     case["pos"], case["sdf"], case["normals"], 0.0, 50.0)


def test_global_context_model_serves_from_arrays(tmp_path):
    """predict_case finds the surface from the wall distance when not given"""
    import torch

    from afrans.models.gnn import build_gnn
    from afrans.serving import save_model

    root = make_fixture(tmp_path)
    cfg = TrainConfig(model="gnn", global_context=4)
    torch.manual_seed(0)
    save_model(root / "model.pt", build_gnn(cfg), cfg)
    model, cfg, norm = load_gnn(root / "model.pt", root / "normaliser.npz")
    case = load_case(root / load_manifest(root)[0]["file"])
    args = (model, cfg, norm, case["pos"], case["sdf"], case["normals"], np.radians(4), 50.0)
    implicit = predict_case(*args)
    explicit = predict_case(*args, surface=case["surface"])
    np.testing.assert_allclose(implicit, explicit)
    assert np.isfinite(implicit).all()


def test_panel_model_gets_the_cp_column_and_its_pressure_back():
    """predict() with cp_inv: one extra input column, and 0.5 U^2 cp_inv added to pressure"""
    import numpy as np
    import torch

    from afrans.graph_dataset import knn_edges
    from afrans.inference import predict
    from afrans.models.gnn import GNN
    from afrans.normalise import Normaliser

    torch.manual_seed(0)
    norm = Normaliser()
    norm.fit_from_stats(np.zeros(7), np.ones(7), np.zeros(4), np.ones(4))
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(30, 7))
    feats[:, 2:4] = [30.0, 40.0]                     # inlet velocity: U = 50
    cp = rng.normal(size=30)
    ei = knn_edges(feats[:, :2], k=4)
    model = GNN(8, 2, n_features=8).eval()
    out = predict(model, norm, feats, ei, cp_inv=cp)
    with torch.no_grad():
        raw = model(torch.from_numpy(np.c_[feats, cp].astype(np.float32)), ei).numpy()
    np.testing.assert_allclose(out[:, 2], raw[:, 2] + 0.5 * 50.0 ** 2 * cp, rtol=1e-5)
    np.testing.assert_allclose(out[:, [0, 1, 3]], raw[:, [0, 1, 3]], rtol=1e-6)


def test_freestream_model_output_is_rescaled_to_the_case_speed():
    import numpy as np
    import torch

    from afrans.graph_dataset import knn_edges, speed_factors
    from afrans.inference import predict
    from afrans.models.gnn import GNN
    from afrans.normalise import Normaliser

    torch.manual_seed(0)
    norm = Normaliser()
    norm.fit_from_stats(np.zeros(7), np.ones(7), np.zeros(4), np.ones(4))
    feats = np.random.default_rng(0).normal(size=(30, 7))
    feats[:, 2:4] = [24.0, 32.0]                     # U = 40
    ei = knn_edges(feats[:, :2], k=4)
    model = GNN(8, 2).eval()
    plain = predict(model, norm, feats, ei)
    scaled = predict(model, norm, feats, ei, freestream=True)
    np.testing.assert_allclose(scaled, plain / speed_factors(40.0), rtol=1e-6)
