"""
Inviscid pressure around an airfoil: a Hess-Smith panel method

Why it is here
--------------
Pressure drag is a small difference of large numbers: the integral of p times
the x-component of the normal, where the front and the back of the airfoil
almost cancel. A GNN that gets the surface pressure 2% wrong can flip its
sign. Most of that pressure is inviscid, and potential flow computes it in
milliseconds and integrates to (almost exactly) zero drag, as d'Alembert says
it must. So the GNN can learn the pressure as a correction to the panel
solution (the boundary layer's displacement, the wake, separation) instead of
from scratch, and the large cancelling part is handled by the physics.

The method (Hess & Smith 1967)
------------------------------
The airfoil outline is cut into n straight panels. Each panel j carries a
source sheet of constant strength sigma_j; all panels carry the same vortex
strength gamma. Unknowns: n sigmas + 1 gamma.

- n equations: no flow through the wall. At each panel's midpoint, the normal
  velocity from the freestream, all sources and all vortices is zero.
- 1 equation: the Kutta condition. A sharp trailing edge needs the flow to
  leave it smoothly: the tangential velocities on the two trailing-edge
  panels are equal in size and opposite in direction (with the clockwise
  ordering below they point opposite ways, so their sum is zero).

The source sheets shape the flow around the thickness; the single vortex
strength sets the circulation, and so the lift (Kutta-Joukowski). Then
surface Cp = 1 - (V_t / U)^2, and anywhere else Cp = 1 - |V|^2 / U^2.

Node order matters: the outline must run clockwise from the trailing edge
(TE -> lower surface -> leading edge -> upper surface -> TE), so that the
outside of every panel is on its left-hand normal. The opposite order puts
the "outside" inside the airfoil, and the solve returns nonsense (a scratch
version that got this wrong gave Cl 0.005 for a cambered airfoil at 6 deg).

Induced velocity of one panel, in its own frame (x' along the panel from its
start A to its end B, length L, y' along the outward normal), for unit strength:

    source:  u' = ln(r_A / r_B) / 2 pi        v' = beta / 2 pi
    vortex:  u' = -beta / 2 pi                v' = ln(r_A / r_B) / 2 pi

r_A, r_B are the distances to the panel ends and beta the angle the panel
subtends at the point (pi just outside the panel's middle). The vortex is the
source rotated by 90 degrees, as for point singularities.

Near the wall
-------------
The outline nodes themselves (AirfRANS's surface points) take the mean Cp
of their two panels: the induced-velocity formulas are singular exactly on
a panel end. Everywhere else the full field is evaluated, down to the first
mesh points ~2e-6 chord off the wall. That was checked on real cases: with
AirfRANS's surface spacing (panels down to ~6e-6 chord at the leading edge)
the field shows no spikes there, and it is closer to the CFD pressure than
copying the nearest surface value outward, which fails within ~0.01 chord
of the leading edge where the pressure changes fast away from the wall.
"""

import numpy as np
from scipy.spatial import cKDTree


def order_polyline(points, segments):
    """
    Closed outline given as points (n, 2) + unordered 2-point segments (n, 2)
    -> point indices in clockwise order, starting at the trailing edge (the
    point with the largest x), without repeating it at the end.

    This is how AirfRANS stores the airfoil (its _aerofoil.vtp: one line
    cell per segment, in no particular order).
    """
    points, segments = np.asarray(points, float), np.asarray(segments, int)
    nbrs = [[] for _ in range(len(points))]
    for a, b in segments:
        nbrs[a].append(b)
        nbrs[b].append(a)
    if any(len(v) != 2 for v in nbrs):
        raise ValueError("outline is not a single closed loop (a point without exactly 2 neighbours)")
    start = int(np.argmax(points[:, 0]))
    order, prev, cur = [start], -1, start
    while True:
        nxt = nbrs[cur][0] if nbrs[cur][0] != prev else nbrs[cur][1]
        if nxt == start:
            break
        order.append(nxt)
        prev, cur = cur, nxt
    if len(order) != len(points):
        raise ValueError("outline has more than one loop")
    order = np.array(order)
    if signed_area(points[order]) > 0:   # counter-clockwise: walk the other way
        order = np.r_[order[0], order[1:][::-1]]
    return order


def signed_area(xy):
    """shoelace formula: > 0 for a counter-clockwise outline"""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _subtended(rel_a, rel_b):
    """
    Angle beta the panel subtends at the point, signed: positive on the
    outward side. It is the angle from (P - A) to (P - B), one atan2 of their
    cross and dot products (in the panel frame that is atan2(y L, x (x - L) + y^2),
    the same as atan2(y, x - L) - atan2(y, x) but with half the trigonometry).
    """
    cross = rel_a[..., 0] * rel_b[..., 1] - rel_a[..., 1] * rel_b[..., 0]
    dot = rel_a[..., 0] * rel_b[..., 0] + rel_a[..., 1] * rel_b[..., 1]
    return np.arctan2(cross, dot)


class Panels:
    """geometry of a closed clockwise outline cut into straight panels"""

    def __init__(self, xy):
        xy = np.asarray(xy, float)
        if signed_area(xy) > 0:
            raise ValueError("outline must be clockwise (TE -> lower -> LE -> upper)")
        self.nodes = xy
        self.a = xy                          # panel j runs from node j ...
        self.b = np.roll(xy, -1, axis=0)     # ... to node j + 1 (the last one closes at the TE)
        d = self.b - self.a
        self.length = np.hypot(d[:, 0], d[:, 1])
        self.t = d / self.length[:, None]                        # unit tangent
        self.n = np.stack([-self.t[:, 1], self.t[:, 0]], axis=1)  # outward for a clockwise outline
        self.mid = 0.5 * (self.a + self.b)

    def __len__(self):
        return len(self.length)

    def induced(self, p, self_panel=None):
        """
        points p (m, 2) -> velocity there from unit-strength source and vortex
        sheets on every panel, global frame: (src, vtx), each (m, n_panels, 2).

        self_panel: (m,) index of the panel whose midpoint each point is, for
        collocation points; their own-panel terms take the limit from outside.
        """
        rel_a = p[:, None, :] - self.a[None]
        rel_b = p[:, None, :] - self.b[None]
        beta = _subtended(rel_a, rel_b)
        log = 0.5 * np.log((rel_a ** 2).sum(-1) / (rel_b ** 2).sum(-1))
        if self_panel is not None:
            rows = np.arange(len(p))
            beta[rows, self_panel] = np.pi
            log[rows, self_panel] = 0.0
        tw = 1.0 / (2 * np.pi)
        us, vs = tw * log, tw * beta              # source, panel frame
        uv, vv = -vs, us                          # vortex = source rotated 90 deg

        def to_global(u, v):
            return u[..., None] * self.t[None] + v[..., None] * self.n[None]

        return to_global(us, vs), to_global(uv, vv)


class PanelSolution:
    """the solved flow around one outline at one angle of attack (unit freestream)"""

    def __init__(self, panels, aoa, sigma, gamma):
        self.panels, self.aoa, self.sigma, self.gamma = panels, aoa, sigma, gamma
        self.v_inf = np.array([np.cos(aoa), np.sin(aoa)])

    def velocity(self, p, chunk=4096):
        """
        (m, 2) points off the wall -> (m, 2) velocity / U.

        Same formulas as Panels.induced, but the strengths are applied in
        each panel's own frame before going to the global frame, so the
        per-panel vectors are never built: two matrix products per chunk.
        This is the expensive call (~1e3 panels x ~1.8e5 mesh points).
        """
        pan = self.panels
        p = np.asarray(p, float)
        out = np.empty_like(p)
        tw = 1.0 / (2 * np.pi)
        for i in range(0, len(p), chunk):
            q = p[i:i + chunk]
            rel_a = q[:, None, :] - pan.a[None]
            rel_b = q[:, None, :] - pan.b[None]
            beta = _subtended(rel_a, rel_b)
            log = 0.5 * np.log((rel_a ** 2).sum(-1) / (rel_b ** 2).sum(-1))
            # source sigma_j + vortex gamma, panel frame: u' = (sigma ln - gamma beta) / 2pi,
            # v' = (sigma beta + gamma ln) / 2pi
            u = tw * (log * self.sigma - self.gamma * beta)
            v = tw * (beta * self.sigma + self.gamma * log)
            out[i:i + chunk] = self.v_inf + u @ pan.t + v @ pan.n
        return out

    def surface_cp(self):
        """Cp at the panel midpoints, from the tangential velocity"""
        src, vtx = self.panels.induced(self.panels.mid, self_panel=np.arange(len(self.panels)))
        v = self.v_inf + np.einsum("mjk,j->mk", src, self.sigma) + self.gamma * vtx.sum(axis=1)
        vt = (v * self.panels.t).sum(-1)
        return 1.0 - vt ** 2

    def node_cp(self):
        """Cp at the outline's nodes: mean of the two panels meeting there"""
        cp = self.surface_cp()
        return 0.5 * (cp + np.roll(cp, 1))

    def forces(self):
        """(cl, cd) from integrating the surface Cp; cd should be ~0 (d'Alembert)"""
        cp = self.surface_cp()
        f = -(cp[:, None] * self.panels.n * self.panels.length[:, None]).sum(0)
        drag = np.array([np.cos(self.aoa), np.sin(self.aoa)])
        lift = np.array([-np.sin(self.aoa), np.cos(self.aoa)])
        return float(f @ lift), float(f @ drag)

    def cp(self, p, near=1e-9):
        """
        Cp = 1 - |V|^2 / U^2 at any points (m, 2) outside the airfoil.
        Points within `near` of an outline node (i.e. the nodes themselves)
        take that node's Cp.
        """
        p = np.asarray(p, float)
        dist, idx = cKDTree(self.panels.nodes).query(p)
        out = self.node_cp()[idx]
        far = dist >= near
        if far.any():
            v = self.velocity(p[far])
            out[far] = 1.0 - (v ** 2).sum(-1)
        return out


def solve(xy, aoa):
    """
    Clockwise outline (n, 2), starting at the trailing edge, + angle of
    attack in radians -> PanelSolution (freestream speed 1; Cp does not
    depend on it).
    """
    panels = Panels(xy)
    n = len(panels)
    src, vtx = panels.induced(panels.mid, self_panel=np.arange(n))
    v_inf = np.array([np.cos(aoa), np.sin(aoa)])

    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    # no flow through the wall at each midpoint
    A[:n, :n] = (src * panels.n[:, None]).sum(-1)
    A[:n, n] = (vtx * panels.n[:, None]).sum(-1).sum(1)
    rhs[:n] = -panels.n @ v_inf
    # Kutta: tangential velocities on the two trailing-edge panels cancel
    at_s = (src * panels.t[:, None]).sum(-1)
    at_v = (vtx * panels.t[:, None]).sum(-1).sum(1)
    A[n, :n] = at_s[0] + at_s[-1]
    A[n, n] = at_v[0] + at_v[-1]
    rhs[n] = -(panels.t[0] + panels.t[-1]) @ v_inf

    x = np.linalg.solve(A, rhs)
    return PanelSolution(panels, aoa, x[:n], x[n])


def naca4(m, p, t, n=200):
    """
    NACA 4-digit outline, clockwise from the trailing edge, sharp TE
    (closed-TE thickness coefficient), cosine spacing. m, p, t as fractions
    (2412 -> 0.02, 0.4, 0.12). For tests and checks.
    """
    beta = np.linspace(0, np.pi, n // 2 + 1)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m > 0:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
        dy = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc, dy = np.zeros_like(x), np.zeros_like(x)
    th = np.arctan(dy)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    # TE -> lower -> LE -> upper, dropping the duplicated LE and the closing TE
    lower = np.stack([xl[::-1], yl[::-1]], 1)
    upper = np.stack([xu[1:-1], yu[1:-1]], 1)
    return np.vstack([lower, upper])
