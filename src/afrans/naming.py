"""
Read a simulation's conditions and airfoil from its name

AirfRANS encodes everything about a case in the folder name:

    airFoil2D_SST_{U}_{aoa}_{m}_{p}_{t}               NACA 4-digit
    airFoil2D_SST_{U}_{aoa}_{L}_{P}_{Q}_{t}           NACA 5-digit

U is the inlet speed (m/s), aoa the angle of attack (degrees). 4-digit: m is
the maximum camber (% chord), p its position (tenths of chord), t the thickness
(% chord). 5-digit: L is the design lift digit (design Cl = 0.15 L), P the
position of maximum camber (twentieths of chord), Q the reflex flag, t the
thickness. Values are continuous, not rounded digits: the dataset samples them.

A scalar force model needs only these numbers, which is why it is so cheap,
and also why it cannot say anything about a shape that is not a NACA airfoil.
"""

from dataclasses import dataclass

import numpy as np

PREFIX = "airFoil2D_SST_"
NU_AIR = 1.56e-5   # kinematic viscosity AirfRANS uses (m^2/s); chord is 1 m, so Re = U / nu


@dataclass(frozen=True)
class Case:
    u: float            # inlet speed, m/s
    aoa: float          # angle of attack, degrees
    family: int         # 4 or 5 (NACA series)
    camber: float       # 4-digit: max camber m (% chord); 5-digit: 0
    design_lift: float  # 5-digit: L (design Cl = 0.15 L); 4-digit: 0
    position: float     # chordwise position of max camber, as a fraction of chord
    reflex: float       # 5-digit: Q; 4-digit: 0
    thickness: float    # % chord

    @property
    def reynolds(self):
        return self.u / NU_AIR


def parse(name):
    """Simulation name -> Case. Raises ValueError for anything else."""
    if not name.startswith(PREFIX):
        raise ValueError(f"not an AirfRANS simulation name: {name!r}")
    try:
        v = [float(s) for s in name[len(PREFIX):].split("_")]
    except ValueError:
        raise ValueError(f"non-numeric field in {name!r}") from None

    if len(v) == 5:
        u, aoa, m, p, t = v
        return Case(u, aoa, 4, camber=m, design_lift=0.0, position=p / 10, reflex=0.0, thickness=t)
    if len(v) == 6:
        u, aoa, L, P, Q, t = v
        return Case(u, aoa, 5, camber=0.0, design_lift=L, position=P / 20, reflex=Q, thickness=t)
    raise ValueError(f"expected 5 (4-digit) or 6 (5-digit) numbers in {name!r}, got {len(v)}")


# Q is left out on purpose: AirfRANS's own generator builds Q=1 cases with the
# ordinary camber line, so in this dataset the flag does not change the shape
# (see the aero-lab-agent 5-digit decision record). Feeding it in would only
# let a flexible model fit noise.
FEATURE_NAMES = (
    "aoa", "aoa_abs", "aoa_sq",
    "camber", "design_lift", "position", "thickness",
    "is_5digit", "log_re",
)


def features(case):
    """Case -> the feature vector the scalar force models use (FEATURE_NAMES order)."""
    a = case.aoa
    return np.array([
        a, abs(a), a * a,
        case.camber, case.design_lift, case.position, case.thickness,
        float(case.family == 5), np.log(case.reynolds),
    ])


def feature_matrix(names):
    """[name, ...] -> (n, len(FEATURE_NAMES)) float array."""
    return np.stack([features(parse(n)) for n in names])
