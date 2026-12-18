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
"""

import numpy as np
from scipy.stats import spearmanr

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
