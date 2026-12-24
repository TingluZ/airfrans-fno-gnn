"""
Scalar force baseline: how well can Cl and Cd be predicted with no fields at all?

    python scripts/precompute_forces.py      # once: CFD coefficients for every sim
    python scripts/force_baseline.py         # fit on train, report on test

Each model maps the 9 numbers in the simulation name (afrans.naming) to one
coefficient. Models, from dumbest to most flexible:

  mean       predict the training mean everywhere (the floor any model must beat)
  linear     ridge on the features
  quadratic  ridge on the features and their pairwise products
  gbm        gradient-boosted trees (scikit-learn), a check that the
             quadratic is not leaving structure on the table

Model choice uses 5-fold cross-validation on the 800 training sims only; the
test split is scored once, for every model, and not used to choose anything.

Writes data/results/forces/baseline_test.json: per-model summaries (same keys
as the GNN's `forces` block, from afrans.forces.force_summary), per-sim test
predictions, the GNN ensemble on the same sims for comparison, and the fitted
quadratic model (plain arrays, so aero-lab-agent can load it without sklearn).
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from afrans.config import RESULTS_DIR
from afrans.force_model import RidgePoly, kfold_predict
from afrans.forces import force_summary
from afrans.naming import FEATURE_NAMES, feature_matrix

sys.path.insert(0, str(Path(__file__).parent))
from precompute_forces import OUT as CFD_FILE
from precompute_forces import load as load_cfd

TARGETS = ("cd", "cd_p", "cd_v", "cl")
ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
GNN_FILE = RESULTS_DIR / "forces" / "results_gnn_forces_test_ensemble.json"
OUT = RESULTS_DIR / "forces" / "baseline_test.json"


class Mean:
    def fit(self, X, y):
        self.m = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def gbm():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=0)


def metrics(pred, true, drag=True):
    """Negative counts only for drag: a negative Cd is impossible, a negative Cl is not."""
    constant = np.ptp(pred) == 0   # the mean model: rank correlation is undefined
    return {
        "mae": float(np.abs(pred - true).mean()),
        "rel_mae": float(np.abs(pred - true).mean() / np.abs(true).mean()),
        "max_err": float(np.abs(pred - true).max()),
        "spearman": None if constant else float(spearmanr(pred, true).statistic),
        "negative": int((pred < 0).sum()) if drag else None,
    }


def pick_alpha(degree, X, y):
    """Ridge strength with the lowest 5-fold CV MAE on the training sims."""
    cv = {a: np.abs(kfold_predict(partial(RidgePoly, degree, a), X, y) - y).mean() for a in ALPHAS}
    return min(cv, key=cv.get)


def model_factory(name, X, y):
    """-> (zero-argument constructor, ridge alpha or None). Ridge alpha is chosen on train only."""
    if name == "mean":
        return Mean, None
    if name == "gbm":
        return gbm, None
    degree = {"linear": 1, "quadratic": 2}[name]
    alpha = pick_alpha(degree, X, y)
    return partial(RidgePoly, degree, alpha), alpha


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cfd", default=str(CFD_FILE))
    p.add_argument("--no-gbm", action="store_true", help="skip the scikit-learn comparison")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    sims = load_cfd(args.cfd)
    train = sorted(n for n, s in sims.items() if s["split"] == "train")
    test = sorted(n for n, s in sims.items() if s["split"] == "test")
    if not train or not test:
        sys.exit(f"{args.cfd} needs both splits; run scripts/precompute_forces.py first")
    Xtr, Xte = feature_matrix(train), feature_matrix(test)
    print(f"{len(train)} train, {len(test)} test sims; features: {', '.join(FEATURE_NAMES)}")

    makers = ["mean", "linear", "quadratic"] + ([] if args.no_gbm else ["gbm"])

    results, preds, fitted = {}, {}, {}
    for t in TARGETS:
        ytr = np.array([sims[n][t] for n in train])
        yte = np.array([sims[n][t] for n in test])
        for name in makers:
            make, alpha = model_factory(name, Xtr, ytr)
            cv = kfold_predict(make, Xtr, ytr)
            model = make().fit(Xtr, ytr)
            pte = model.predict(Xte)
            drag = t.startswith("cd")
            results.setdefault(name, {})[t] = {"alpha": alpha, "cv_train": metrics(cv, ytr, drag),
                                               "test": metrics(pte, yte, drag)}
            preds.setdefault(name, {})[t] = pte
            if name == "quadratic":
                fitted[t] = model.to_dict()

    # same headline block as the GNN results, for a like-for-like comparison
    def rows(name):
        return [{"cl": float(preds[name]["cl"][i]), "cd": float(preds[name]["cd"][i]),
                 "cl_true": sims[n]["cl"], "cd_true": sims[n]["cd"]} for i, n in enumerate(test)]

    summaries = {name: force_summary(rows(name)) for name in makers}

    gnn = None
    if GNN_FILE.exists():
        g = {r["name"]: r for r in json.loads(GNN_FILE.read_text())["forces_per_sim"]}
        if all(n in g for n in test):
            gnn = force_summary([{"cl": g[n]["cl"], "cd": g[n]["cd"],
                                  "cl_true": sims[n]["cl"], "cd_true": sims[n]["cd"]} for n in test])

    print(f"\ntest split, {len(test)} sims   (cv = 5-fold on train)")
    print(f"{'model':<10} {'target':<5} {'cv MAE':>8} {'test MAE':>9} {'rel':>6} {'Spearman':>9} {'neg':>4}")
    for name in makers:
        for t in TARGETS:
            r = results[name][t]["test"]
            rho = "" if r["spearman"] is None else f"{r['spearman']:.3f}"
            neg = "" if r["negative"] is None else r["negative"]
            print(f"{name:<10} {t:<5} {results[name][t]['cv_train']['mae']:8.5f} {r['mae']:9.5f} "
                  f"{r['rel_mae']:6.1%} {rho:>9} {neg:>4}")
    if gnn:
        print(f"{'GNN ens.':<10} cd    {'':>8} {gnn['cd_mae']:9.5f} {'':>6} {gnn['cd_spearman']:9.3f} "
              f"{gnn['cd_negative']:4d}")
        print(f"{'GNN ens.':<10} cl    {'':>8} {gnn['cl_mae']:9.5f} {'':>6} {gnn['cl_spearman']:9.3f}")

    body = {
        "features": list(FEATURE_NAMES),
        "n_train": len(train), "n_test": len(test),
        "models": results,
        "forces": summaries,
        "gnn_ensemble_forces": gnn,
        "quadratic_model": fitted,
        "per_sim": [{"name": n, **{f"{name}_{t}": float(preds[name][t][i]) for name in makers for t in TARGETS},
                     **{f"{t}_true": sims[n][t] for t in TARGETS}} for i, n in enumerate(test)],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
