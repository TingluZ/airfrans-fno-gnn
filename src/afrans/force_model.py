"""
Scalar force model: Cl and Cd straight from the case parameters

The GNN predicts ~180k field values and integrates them to get forces. This
model skips the fields: it maps the 9 numbers in the simulation name
(afrans.naming.FEATURE_NAMES) to each coefficient with a ridge regression on
the features and their pairwise products (a full quadratic).

Why a quadratic is enough: over AirfRANS's range (attached or mildly
separated flow), drag grows smoothly with angle (roughly Cd0 + k Cl^2, and Cl
is close to linear in angle), with thickness (more form drag) and slowly
falls with Reynolds number (thinner boundary layer). Those are low-order
effects plus interactions, which is exactly what the pairwise products give.

Plain NumPy, and the fitted model is a handful of arrays (to_dict/from_dict),
so aero-lab-agent can run it without scikit-learn or torch.
"""

import numpy as np


def _expand(Z, degree):
    """Standardised features -> [Z] (degree 1) or [Z, z_i * z_j for i <= j] (degree 2)."""
    if degree == 1:
        return Z
    i, j = np.triu_indices(Z.shape[1])
    return np.hstack([Z, Z[:, i] * Z[:, j]])


class RidgePoly:
    """
    Ridge regression on standardised features expanded to `degree` (1 or 2).

    Standardising first matters: Re is ~1e6 and log Re ~14, camber ~0-9,
    angle ~-5..15; without it the penalty would shrink each term by an
    amount set by its units instead of by how much it helps.
    The intercept is not penalised (targets are centred instead).
    """

    def __init__(self, degree=2, alpha=1e-2):
        if degree not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        self.degree, self.alpha = degree, float(alpha)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0   # a constant feature (e.g. one family only) stays harmless
        A = _expand((X - self.mu) / self.sd, self.degree)
        self.a_mu, self.a_sd = A.mean(0), A.std(0)
        self.a_sd[self.a_sd == 0] = 1.0
        A = (A - self.a_mu) / self.a_sd
        self.y_mu = y.mean()
        n_terms = A.shape[1]
        self.w = np.linalg.solve(A.T @ A + self.alpha * len(y) * np.eye(n_terms), A.T @ (y - self.y_mu))
        return self

    def predict(self, X):
        A = _expand((np.asarray(X, float) - self.mu) / self.sd, self.degree)
        return ((A - self.a_mu) / self.a_sd) @ self.w + self.y_mu

    def to_dict(self):
        keys = ("mu", "sd", "a_mu", "a_sd", "w")
        return {"degree": self.degree, "alpha": self.alpha, "y_mu": float(self.y_mu),
                **{k: getattr(self, k).tolist() for k in keys}}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["degree"], d["alpha"])
        m.y_mu = d["y_mu"]
        for k in ("mu", "sd", "a_mu", "a_sd", "w"):
            setattr(m, k, np.asarray(d[k], float))
        return m


def kfold_predict(make_model, X, y, k=5, seed=0):
    """Out-of-fold predictions: each sim predicted by a model that never saw it."""
    idx = np.random.default_rng(seed).permutation(len(y))
    out = np.empty(len(y))
    for fold in np.array_split(idx, k):
        train = np.setdiff1d(idx, fold)
        out[fold] = make_model().fit(X[train], y[train]).predict(X[fold])
    return out
