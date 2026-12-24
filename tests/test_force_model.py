import numpy as np
import pytest

from afrans.force_model import RidgePoly, kfold_predict


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 3)) * [10, 5, 1] + [0, 0, 14]   # mixed scales, like aoa / camber / log Re
    y = 0.01 + 2e-4 * X[:, 0] ** 2 + 1e-3 * X[:, 0] * X[:, 1] - 3e-3 * (X[:, 2] - 14)
    return X, y


def test_quadratic_recovers_a_quadratic():
    X, y = _data()
    m = RidgePoly(degree=2, alpha=1e-8).fit(X, y)
    assert np.abs(m.predict(X) - y).max() < 1e-8


def test_linear_cannot_fit_the_square():
    X, y = _data()
    lin = np.abs(RidgePoly(degree=1, alpha=1e-8).fit(X, y).predict(X) - y).mean()
    assert lin > 1e-3


def test_round_trip_through_dict():
    X, y = _data()
    m = RidgePoly(2, 1e-3).fit(X, y)
    m2 = RidgePoly.from_dict(m.to_dict())
    np.testing.assert_allclose(m2.predict(X), m.predict(X), rtol=0, atol=1e-15)


def test_constant_feature_is_harmless():
    X, y = _data()
    X = np.hstack([X, np.ones((len(X), 1))])   # e.g. a split with only 4-digit airfoils
    assert np.isfinite(RidgePoly(2, 1e-3).fit(X, y).predict(X)).all()


def test_bad_degree():
    with pytest.raises(ValueError):
        RidgePoly(degree=3)


def test_kfold_never_sees_its_own_point():
    # 1-nearest-neighbour "model": perfect on points it was fitted on,
    # so any leak would show up as zero out-of-fold error
    class NN:
        def fit(self, X, y):
            self.X, self.y = X, y
            return self

        def predict(self, X):
            return self.y[np.argmin(((X[:, None] - self.X[None]) ** 2).sum(-1), 1)]

    X, y = _data(100)
    out = kfold_predict(NN, X, y, k=5)
    assert (np.abs(out - y) > 0).all()
