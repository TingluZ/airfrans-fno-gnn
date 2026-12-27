import numpy as np

from afrans.forces import force_coefficients, force_summary, spread_vs_error, wall_slip


class FakeSim:
    """stands in for af.Simulation: records the fields it was given"""

    def force_coefficient(self, reference=False):
        if reference:
            return (0.01, 0.004, 0.006), (0.5, 0.49, 0.01)
        return (float(self.pressure.sum()), 0.0, 0.0), (float(self.velocity.sum()), 0.0, 0.0)


def test_force_coefficients_integrates_the_prediction_and_the_cfd_solution():
    pred = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 0.0]])
    f_pred, f_true = force_coefficients(FakeSim(), pred)
    assert f_pred["cl"] == 3.0 and f_pred["cd"] == 4.0  # computed from pred
    assert f_true == {"cd": 0.01, "cd_p": 0.004, "cd_v": 0.006,
                      "cl": 0.5, "cl_p": 0.49, "cl_v": 0.01}


def test_force_summary():
    rows = [{"cl": 0.5, "cl_true": 0.6, "cd": -0.01, "cd_true": 0.01},
            {"cl": 1.0, "cl_true": 1.2, "cd": 0.02, "cd_true": 0.012},
            {"cl": 1.5, "cl_true": 1.4, "cd": 0.03, "cd_true": 0.02}]
    s = force_summary(rows)
    assert np.isclose(s["cl_mae"], (0.1 + 0.2 + 0.1) / 3)
    assert s["cd_negative"] == 1
    assert np.isclose(s["cl_spearman"], 1.0)  # ranks preserved despite the errors


def test_spread_that_tracks_error_has_positive_correlation():
    truth = np.zeros(4)
    members = [[0.0, 0.0], [0.1, -0.1], [0.3, 0.0], [0.6, 0.2]]  # wider spread, larger |mean|
    s = spread_vs_error(members, truth)
    assert s["spread_error_spearman"] > 0.9
    assert np.isclose(s["cl_spread_max"], 0.4)


def test_wall_slip_is_zero_for_no_slip():
    pred = np.zeros((3, 4))
    pred[2, 0] = 50.0  # a field point, not on the surface
    assert wall_slip(pred, np.array([True, True, False]), u_inf=50.0) == 0.0


def _square_foil_sim(u=50.0, aoa_deg=0.0, side=0.5):
    """
    Stand-in for af.Simulation with a real pyvista polyline: a closed square of
    the given side, its 4 corners as both the airfoil points and the 'surface'
    nodes of a 6-node internal mesh (2 extra non-surface nodes, shuffled order).
    """
    import pyvista as pv

    corners = np.array([[0, 0], [side, 0], [side, side], [0, side]], float)
    foil = pv.PolyData(np.c_[corners, np.zeros(4)], lines=[5, 0, 1, 2, 3, 0])
    foil = foil.compute_cell_sizes(area=False, volume=False)

    class Sim:
        pass

    s = Sim()
    s.airfoil = foil
    s.airfoil_position = corners
    s.position = np.array([[2.0, 2.0], corners[2], corners[0], [3.0, 1.0], corners[3], corners[1]])
    s.surface = np.array([False, True, True, False, True, True])
    s.inlet_velocity = np.array(u)
    s.angle_of_attack = np.array(np.radians(aoa_deg))
    return s


def test_viscous_coefficients_of_uniform_shear():
    """
    Constant shear tau along the whole closed outline integrates to
    tau * perimeter, so Cd_v = tau_x * 4 * side / (0.5 U^2) at zero angle
    and the lift part follows the rotation into the inflow frame.
    """
    from afrans.forces import viscous_coefficients

    s = _square_foil_sim(u=50.0, side=0.5)
    tau = np.array([3.0, 1.0])
    cd_v, cl_v = viscous_coefficients(s, np.tile(tau, (4, 1)))
    q = 0.5 * 50.0 ** 2
    assert np.isclose(cd_v, tau[0] * 2.0 / q) and np.isclose(cl_v, tau[1] * 2.0 / q)

    s = _square_foil_sim(u=50.0, aoa_deg=90.0, side=0.5)   # inflow along +y: drag is tau_y
    cd_v, cl_v = viscous_coefficients(s, np.tile(tau, (4, 1)))
    assert np.isclose(cd_v, tau[1] * 2.0 / q) and np.isclose(cl_v, -tau[0] * 2.0 / q)


def test_shear_output_scaling_round_trip():
    from afrans.config import CF_SCALE
    from afrans.forces import shear_from_output

    # an output of 1 is a skin-friction coefficient of CF_SCALE
    assert np.isclose(shear_from_output([1.0], 40.0)[0], CF_SCALE * 0.5 * 40.0 ** 2)


def test_with_shear_head_replaces_only_the_viscous_part():
    from afrans.forces import with_shear_head

    f = {"cd": 0.03, "cd_p": 0.01, "cd_v": 0.02, "cl": 0.5, "cl_p": 0.49, "cl_v": 0.01}
    g = with_shear_head(f, 0.006, 0.0001)
    assert np.isclose(g["cd"], 0.016) and np.isclose(g["cl"], 0.4901)
    assert g["cd_v_field"] == 0.02 and g["cd_p"] == 0.01


DATA = "/tmp/afdata/Dataset"   # optional: any folder holding a few raw AirfRANS sims


def test_cfd_shear_reproduces_the_dataset_viscous_drag():
    """
    The check that the shear target and its integration are right: feeding
    AirfRANS's own wall shear through the training target's scaling and back
    must give exactly the Cd_v that force_coefficient(reference=True) reports.
    Needs raw data, so it runs only where some is available (AFRANS_TEST_DATA).
    """
    import os

    import pytest

    root = os.environ.get("AFRANS_TEST_DATA", DATA)
    if not os.path.isdir(root):
        pytest.skip("no raw AirfRANS simulations available")
    import airfrans as af

    from afrans.forces import shear_from_output, viscous_coefficients
    from afrans.graph_dataset import wall_shear_target

    names = sorted(n for n in os.listdir(root) if n.startswith("airFoil2D_"))[:2]
    for name in names:
        s = af.Simulation(root=root, name=name)
        target = wall_shear_target(s)
        assert (target[~s.surface] == 0).all()
        cd_v, cl_v = viscous_coefficients(s, shear_from_output(target[s.surface], float(s.inlet_velocity)))
        (_, _, cd_v_ref), (_, _, cl_v_ref) = s.force_coefficient(reference=True)
        assert np.isclose(cd_v, cd_v_ref, rtol=1e-5) and np.isclose(cl_v, cl_v_ref, rtol=1e-4, atol=1e-7)


def _real_sim_or_skip():
    import os

    import pytest

    root = os.environ.get("AFRANS_TEST_DATA", DATA)
    if not os.path.isdir(root):
        pytest.skip("no raw AirfRANS simulations available")
    names = sorted(n for n in os.listdir(root) if n.startswith("airFoil2D_"))
    return root, names


def test_drag_weights_reproduce_the_dataset_drag():
    """Cd as a weighted sum over surface nodes equals AirfRANS's own Cd_p and Cd_v exactly"""
    import airfrans as af

    from afrans.forces import drag_weights

    root, names = _real_sim_or_skip()
    for name in names[:2]:
        s = af.Simulation(root=root, name=name)
        w = drag_weights(s).astype(np.float64)
        a = float(s.angle_of_attack)
        tau = s.wallshearstress(reference=True)
        cd_p = (w[:, 0] * s.pressure[:, 0]).sum()
        cd_v = (w[:, 1] * (tau @ [np.cos(a), np.sin(a)])).sum()
        (_, cd_p_ref, cd_v_ref), _ = s.force_coefficient(reference=True)
        assert (w[~s.surface] == 0).all()
        assert np.isclose(cd_p, cd_p_ref, rtol=1e-4) and np.isclose(cd_v, cd_v_ref, rtol=1e-4)
        wl = drag_weights(s, lift=True).astype(np.float64)
        cl_p = (wl[:, 0] * s.pressure[:, 0]).sum()
        cl_v = (wl[:, 1] * (tau @ [-np.sin(a), np.cos(a)])).sum()
        _, (_, cl_p_ref, cl_v_ref) = s.force_coefficient(reference=True)
        assert np.isclose(cl_p, cl_p_ref, rtol=1e-4) and np.isclose(cl_v, cl_v_ref, rtol=1e-3)


def test_drag_term_recovers_the_cfd_drag_through_every_target_transform(monkeypatch):
    """
    The whole chain the Cd loss relies on: a graph built with every extra,
    through panel_inputs and freestream_scale, then DragTerm on its targets,
    gives the dataset's Cd. So normalising, the panel correction and the
    freestream rescaling are all undone correctly inside the loss.
    """
    from pathlib import Path

    import airfrans as af
    import torch

    import afrans.graph_dataset as gd
    from afrans.engine import DragTerm
    from afrans.normalise import Normaliser

    root, names = _real_sim_or_skip()
    monkeypatch.setattr(gd, "DATA_ROOT", Path(root))
    norm = Normaliser()
    norm.fit_from_stats(np.array([0.5, 0.01, 61.5, 4.9, 0.23, 0.0, 0.0]),
                        np.array([0.7, 0.34, 17.8, 6.2, 0.48, 0.04, 0.06]),
                        np.array([42.5, 9.8, -450.0, 7.8e-4]), np.array([29.6, 30.8, 2937.0, 2.9e-3]))
    name = names[0]
    d = gd.build_graph(name, norm, wall_shear=True, panel=True, drag=True, lift=True)
    d = gd.freestream_scale(gd.panel_inputs(d, norm), norm)
    cd_pred, cd_true = DragTerm(norm, panel=True, freestream=True)(d.y, d.wss, d)
    cl_pred, cl_true = DragTerm(norm, panel=True, freestream=True, lift=True)(d.y, d.wss, d)
    (cd, _, _), (cl, _, _) = af.Simulation(root=root, name=name).force_coefficient(reference=True)
    assert cd_true.shape == (1,) and np.isclose(float(cd_true[0]), cd, rtol=2e-3)
    assert np.isclose(float(cl_true[0]), cl, rtol=2e-3)
    torch.testing.assert_close(cd_pred, cd_true)   # outputs equal to the targets: no error
    torch.testing.assert_close(cl_pred, cl_true)
