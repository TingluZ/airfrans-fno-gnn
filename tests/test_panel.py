"""
Physics checks for the panel method. Potential flow has exact answers to
test against: no lift on a symmetric airfoil at zero angle, zero drag on any
airfoil (d'Alembert), a lift slope close to 2 pi per radian (thin-airfoil
theory, a little more for thicker sections), and Cp -> 0 far away.
"""

import numpy as np
import pytest

from afrans.panel import Panels, naca4, order_polyline, signed_area, solve

DEG = np.pi / 180


def test_outline_is_clockwise_from_the_trailing_edge():
    xy = naca4(0.02, 0.4, 0.12)
    assert signed_area(xy) < 0
    assert np.argmax(xy[:, 0]) == 0 and xy[0, 0] == pytest.approx(1.0)
    assert xy[1, 1] < xy[-1, 1]   # first step goes along the lower surface


def test_counter_clockwise_outline_is_refused():
    with pytest.raises(ValueError, match="clockwise"):
        Panels(naca4(0, 0.4, 0.12)[::-1])


def test_symmetric_airfoil_at_zero_angle_has_no_lift():
    cl, cd = solve(naca4(0, 0.4, 0.12), 0.0).forces()
    assert abs(cl) < 1e-6


@pytest.mark.parametrize("m", [0.0, 0.04])
@pytest.mark.parametrize("aoa", [-4, 2, 8, 14])
def test_no_drag_in_potential_flow(m, aoa):
    """
    d'Alembert: inviscid drag is zero; what is left is discretisation error,
    which halves when the panel count doubles (first order). With 400 panels
    it stays below 1e-3; AirfRANS outlines have ~1000.
    """
    _, cd = solve(naca4(m, 0.4, 0.12, n=400), aoa * DEG).forces()
    assert abs(cd) < 1e-3


def test_lift_slope():
    """thin-airfoil theory gives 2 pi / rad; thickness adds ~0.77 t (12% -> ~1.09x)"""
    xy = naca4(0, 0.4, 0.12)
    slope = (solve(xy, 4 * DEG).forces()[0] - solve(xy, 0.0).forces()[0]) / (4 * DEG)
    assert slope == pytest.approx(2 * np.pi * (1 + 0.77 * 0.12), rel=0.03)


def test_camber_gives_lift_at_zero_angle():
    """NACA 2412: zero-lift angle about -2.1 deg, so Cl(0) ~ 0.25"""
    cl, _ = solve(naca4(0.02, 0.4, 0.12), 0.0).forces()
    assert cl == pytest.approx(0.25, abs=0.02)


def test_order_polyline_recovers_the_outline_from_shuffled_segments():
    xy = naca4(0.02, 0.4, 0.12, n=60)
    n = len(xy)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)             # points in random storage order
    pts = xy[perm]
    where = np.argsort(perm)              # original index -> storage index
    segs = np.stack([where, np.roll(where, -1)], 1)[rng.permutation(n)]
    segs[::2] = segs[::2, ::-1]           # and segments in either direction
    order = order_polyline(pts, segs)
    np.testing.assert_array_equal(pts[order], xy)


def test_field_matches_the_surface_and_vanishes_far_away():
    sol = solve(naca4(0.02, 0.4, 0.12), 5 * DEG)
    p = sol.panels
    j = 150                                    # a panel on the upper surface
    just_off = p.mid[j] + 1e-5 * p.n[j]
    assert sol.cp(just_off[None])[0] == pytest.approx(sol.surface_cp()[j], abs=0.01)
    # far away the airfoil looks like a point vortex of circulation Cl / 2 (U = c = 1):
    # straight above it, Cp ~ -2 v = -Cl / (2 pi r)
    cl = sol.forces()[0]
    for r in (30.0, 60.0):
        assert sol.cp(np.array([[0.25, r]]))[0] == pytest.approx(-cl / (2 * np.pi * r), rel=0.03)
    # outline nodes themselves take the mean of their two panels
    np.testing.assert_allclose(sol.cp(p.nodes), sol.node_cp())


def test_stagnation_point_has_cp_one():
    """somewhere near the leading edge the flow stops: max Cp ~ 1, never above"""
    cp = solve(naca4(0.02, 0.4, 0.12), 5 * DEG).surface_cp()
    assert 0.98 < cp.max() <= 1.0


DATA = "/tmp/afdata/Dataset"


def test_on_airfrans_outlines():
    """
    On real AirfRANS outlines (~1000 surface points, sharp trailing edge):
    inviscid lift a little above the CFD pressure lift (no boundary layer),
    and the potential-flow pressure much closer to the CFD pressure than zero
    is, away from the wake. Needs raw data (AFRANS_TEST_DATA).
    """
    import os

    root = os.environ.get("AFRANS_TEST_DATA", DATA)
    if not os.path.isdir(root):
        pytest.skip("no raw AirfRANS simulations available")
    import airfrans as af

    name = sorted(n for n in os.listdir(root) if n.startswith("airFoil2D_"))[0]
    s = af.Simulation(root=root, name=name)
    segs = np.asarray(s.airfoil.lines).reshape(-1, 3)[:, 1:]
    sol = solve(s.airfoil_position[order_polyline(s.airfoil_position, segs)], float(s.angle_of_attack))
    cl, cd = sol.forces()
    (_, _, _), (_, cl_p, _) = s.force_coefficient(reference=True)
    assert 1.0 < cl / cl_p < 1.2
    assert abs(cd) < 2e-3

    q = 0.5 * float(s.inlet_velocity) ** 2
    near = np.where((s.sdf[:, 0] > 0) & (s.sdf[:, 0] < 0.01) & (s.position[:, 0] < 1.0))[0][::20]
    cp_cfd = s.pressure[near, 0] / q
    err = np.sqrt(((sol.cp(s.position[near]) - cp_cfd) ** 2).mean())
    assert err < 0.5 * np.sqrt((cp_cfd ** 2).mean())
