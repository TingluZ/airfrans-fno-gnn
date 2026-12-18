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
