"""
Lift and drag from predicted fields -- the numbers an engineer actually uses

Field errors (metrics.relative_l2) can look fine while the forces are
useless: lift and drag are integrals over the ~0.6% of points on the
airfoil surface, and drag in particular is a small difference of large
pressure forces. So force coefficients are measured directly.

Integration is AirfRANS's own (`Simulation.force_coefficient`), the
definition its benchmark uses:
  pressure part: -closed_integral(p * n ds), with p on the surface points
  viscous part:  closed_integral(tau_w ds), tau_w from the velocity gradient
                 at the wall, computed on the CFD mesh cells (so it depends
                 on the predicted velocity at the first points off the wall)
Both are divided by 0.5 * rho * U^2 * chord and projected on the drag
(along the inflow) and lift (perpendicular) directions.

A model with a wall-shear output (models.gnn, wall_shear=True) predicts tau_w
itself; viscous_coefficients integrates that the same way, so the viscous
part no longer depends on the velocity just off the wall.
"""

import numpy as np
from scipy.stats import spearmanr

from afrans.config import CF_SCALE

FORCE_KEYS = ("cd", "cd_p", "cd_v", "cl", "cl_p", "cl_v")


def _flatten(coef):
    (cd, cdp, cdv), (cl, clp, clv) = coef
    return dict(zip(FORCE_KEYS, (float(v) for v in (cd, cdp, cdv, cl, clp, clv))))


def force_coefficients(sim, pred):
    """
    af.Simulation + (N, 4) prediction in physical units (vx, vy, p, nu_t)
    -> ({cd, cd_p, cd_v, cl, cl_p, cl_v} predicted, same for the CFD solution)

    Overwrites sim's velocity/pressure/nu_t attributes with the prediction:
    that is how airfrans integrates anything other than its stored solution
    (the reference=True call reads the stored mesh data, not the attributes).
    """
    pred = np.asarray(pred, dtype=np.float64)
    sim.velocity = pred[:, 0:2]
    sim.pressure = pred[:, 2:3]
    sim.nu_t = pred[:, 3:4]
    return _flatten(sim.force_coefficient()), _flatten(sim.force_coefficient(reference=True))


def shear_from_output(shear, u_inf):
    """model's wall-shear output (units of CF_SCALE * 0.5 U^2) -> kinematic shear, m^2/s^2"""
    return np.asarray(shear, dtype=np.float64) * CF_SCALE * 0.5 * float(u_inf) ** 2


def viscous_coefficients(sim, wss_surface):
    """
    af.Simulation + kinematic wall shear on its surface nodes ((n_surface, 2),
    in the order of sim.surface) -> (cd_v, cl_v)

    The viscous half of Simulation.force(), with tau_w given instead of
    derived from the velocity: tau_w is moved to the airfoil polyline's
    points, averaged onto its segments (point -> cell data), multiplied by
    segment length, summed, rotated into the inflow frame and divided by
    0.5 U^2 (rho cancels: the shear is kinematic). Fed the CFD shear, this
    returns exactly the dataset's Cd_v (tests/test_forces.py).
    """
    from airfrans.reorganize import reorganize

    wss = reorganize(sim.position[sim.surface], sim.airfoil_position, np.asarray(wss_surface, np.float64))
    foil = sim.airfoil.copy()
    foil.point_data["wss"] = wss
    foil = foil.ptc(pass_point_data=False)
    fx, fy = (foil.cell_data["wss"] * foil.cell_data["Length"].reshape(-1, 1)).sum(axis=0)
    a, q = float(sim.angle_of_attack), 0.5 * float(sim.inlet_velocity) ** 2
    return float((np.cos(a) * fx + np.sin(a) * fy) / q), float((-np.sin(a) * fx + np.cos(a) * fy) / q)


def drag_weights(sim, lift=False):
    """
    af.Simulation -> (N, 2) float32 per-node weights that make drag a plain
    weighted sum over the surface nodes (zero elsewhere):

        Cd = sum_i  w_p[i] * p_i  +  w_v[i] * (tau_i . d)

    p kinematic pressure, tau kinematic wall shear, d the inflow direction.
    This is AirfRANS's force_coefficient written out: each airfoil segment
    takes the mean of its two end points, times its length (and, for
    pressure, its normal), summed and projected on d, over 0.5 U^2. A
    point's weight is half of each of its two segments. Note AirfRANS's
    segment normal is the mean of the two points' normals, not the segment's
    own (the difference is ~4% of Cd_p); the same is used here, so fed the
    CFD fields this gives exactly its Cd (tests/test_forces.py).

    Being linear in p and tau, the sum is differentiable through the model's
    outputs, which is what the Cd loss needs (engine.DragTerm).

    lift=True gives the same for Cl: d is then AirfRANS's lift direction,
    (-sin a, cos a), the inflow direction turned 90 degrees anticlockwise.
    """
    from airfrans.reorganize import reorganize

    foil = sim.airfoil
    segs = np.asarray(foil.lines).reshape(-1, 3)[:, 1:]
    point_n = np.asarray(foil.point_data["Normals"])[:, :2]
    seg_n = 0.5 * (point_n[segs[:, 0]] + point_n[segs[:, 1]])
    length = np.asarray(foil.cell_data["Length"])
    wp = np.zeros((foil.n_points, 2))
    wv = np.zeros(foil.n_points)
    for end in (0, 1):
        np.add.at(wp, segs[:, end], 0.5 * seg_n * length[:, None])
        np.add.at(wv, segs[:, end], 0.5 * length)
    a = float(sim.angle_of_attack)
    q = 0.5 * float(sim.inlet_velocity) ** 2
    d = np.array([-np.sin(a), np.cos(a)]) if lift else np.array([np.cos(a), np.sin(a)])
    w_airfoil = np.c_[wp @ d, wv] / q
    out = np.zeros((len(sim.position), 2), dtype=np.float32)
    out[sim.surface] = reorganize(sim.airfoil_position, sim.position[sim.surface], w_airfoil)
    return out


def with_shear_head(f_pred, cd_v, cl_v):
    """
    Force dict from force_coefficients -> the same with the viscous part taken
    from the wall-shear output. The velocity-gradient values are kept as
    cd_v_field / cl_v_field for comparison.
    """
    out = dict(f_pred, cd_v_field=f_pred["cd_v"], cl_v_field=f_pred["cl_v"], cd_v=cd_v, cl_v=cl_v)
    out["cd"] = out["cd_p"] + cd_v
    out["cl"] = out["cl_p"] + cl_v
    return out


def wall_slip(pred, surface, u_inf):
    """mean |velocity| on the surface / U. No-slip says 0."""
    return float(np.linalg.norm(pred[surface, 0:2], axis=1).mean() / u_inf)


def force_summary(rows):
    """
    rows: one dict per simulation with cl, cd (predicted), cl_true, cd_true
    -> headline numbers over the set

    - MAE in Cl and Cd: the error a user sees
    - Spearman rank correlation: does the model at least order designs
      correctly (AirfRANS reports this; it is what design ranking needs)
    - negative Cd count: physically impossible for an airfoil in steady flow
    """
    cl = np.array([r["cl"] for r in rows])
    cd = np.array([r["cd"] for r in rows])
    cl_t = np.array([r["cl_true"] for r in rows])
    cd_t = np.array([r["cd_true"] for r in rows])
    n = len(rows)
    return {
        "n_sims": n,
        "cl_mae": float(np.abs(cl - cl_t).mean()),
        "cd_mae": float(np.abs(cd - cd_t).mean()),
        "cd_mean_true": float(cd_t.mean()),
        "cl_spearman": float(spearmanr(cl, cl_t).statistic) if n > 2 else float("nan"),
        "cd_spearman": float(spearmanr(cd, cd_t).statistic) if n > 2 else float("nan"),
        "cd_negative": int((cd < 0).sum()),
    }


def spread_vs_error(cl_members, cl_true):
    """
    Seed ensemble as a trust signal: per simulation, the Cl spread across
    members (max - min) and the error of their mean. If the spread is a
    useful warning, large spread should go with large error: positive
    Spearman correlation.

    cl_members: (n_sims, n_members); cl_true: (n_sims,)
    """
    m = np.asarray(cl_members, dtype=np.float64)
    spread = m.max(axis=1) - m.min(axis=1)
    err = np.abs(m.mean(axis=1) - np.asarray(cl_true))
    rho = float(spearmanr(spread, err).statistic) if len(m) > 2 else float("nan")
    return {"cl_spread_mean": float(spread.mean()), "cl_spread_max": float(spread.max()),
            "spread_error_spearman": rho}
