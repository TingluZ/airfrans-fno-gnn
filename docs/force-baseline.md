# Scalar force baseline

Step 1 of the drag work (steps 2 to 4 are in [drag-field-model.md](drag-field-model.md)).
Question: with no flow field at all, how well can Cl and Cd be predicted from the case parameters? The answer is the bar the GNN's integrated drag has to reach.

## Setup

- **Targets.** AirfRANS's own integrals of the CFD solution,
  `Simulation.force_coefficient(reference=True)`, for all 1000 simulations, cached by
  `scripts/precompute_forces.py` in `data/results/forces/cfd_coefficients.json`. On the 200 test
  sims they match the `*_true` values in the GNN evaluation to 2e-4 relative.
- **Features** (`src/afrans/naming.py`): angle, |angle|, angle², 4-digit camber, 5-digit design
  lift, camber position (fraction of chord), thickness, a 5-digit flag, log Re. All read from the
  simulation name. The 5-digit reflex flag Q is left out: AirfRANS builds its Q=1 cases with the
  ordinary camber line, so the flag does not change the shape.
- **Models** (`scripts/force_baseline.py`): training mean; ridge on the features (linear); ridge
  on the features and their pairwise products (quadratic, `src/afrans/force_model.py`);
  scikit-learn gradient boosting as a check.
- **Protocol.** Fit on the 800 training sims (train + val of the GNN split: the val split only
  exists for the GNN's early stopping). Ridge strength picked by 5-fold cross-validation on those
  800. The 200 test sims are scored once, for every model, and used to choose nothing.

## Results (200 test simulations)

From `data/results/forces/baseline_test.json`.

| model | Cd MAE | Cd rel. | Cd Spearman | Cd_p MAE | Cd_v MAE | Cl MAE | Cl Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| training mean | 0.00343 | 27.1% | – | 0.00369 | 0.00047 | 0.498 | – |
| linear | 0.00097 | 7.7% | 0.944 | 0.00103 | 0.00015 | 0.072 | 0.985 |
| quadratic | 0.00063 | 5.0% | 0.969 | 0.00068 | 0.00010 | 0.033 | 0.996 |
| gradient boosting | 0.00059 | 4.6% | 0.957 | 0.00060 | 0.00008 | 0.035 | 0.996 |
| GNN, 3-seed ensemble | 0.01784 | – | −0.209 | 0.0132 | 0.0078 | 0.086 | 0.980 |

No model predicts a negative Cd. The 5-fold cross-validation MAE on train (quadratic Cd 0.00076)
is close to the test MAE, so the ridge strength is not overfitted to a lucky split.

**Go / stop.** The plan's bar was test Cd MAE ≤ 0.001 and Spearman ≥ 0.95. The quadratic model
passes both.

## Where it is wrong

Quadratic Cd error by angle of attack:

| angle | sims | Cd MAE | relative |
|---|---:|---:|---:|
| −5° to 0° | 55 | 0.00065 | 6.9% |
| 0° to 5° | 46 | 0.00041 | 4.4% |
| 5° to 10° | 61 | 0.00048 | 3.6% |
| 10° to 16° | 38 | 0.00113 | 5.4% |

4-digit and 5-digit airfoils have the same error (0.00063 and 0.00064). The five worst cases are
high angles (12° to 14°) on thin sections (5.7% to 6.7% thick) or a thick, highly cambered
section; there the flow starts to separate and drag rises faster than a quadratic allows.

## What it means

- **For the GNN.** Its integrated drag is five times worse than a constant and about 30 times
  worse than this model. The field route (wall shear head, panel-method pressure residual, Cd
  loss) is judged against 0.0006. A realistic target for the field model is Cd MAE < 0.002 with
  no negative Cd; the scalar model will likely stay ahead on MAE, and the field model's value is
  consistency between its fields and its forces.
- **Limits.** The scalar model only knows NACA 4- and 5-digit shapes inside the AirfRANS ranges
  (angle −5° to 15°, Re 2e6 to 6e6). It says nothing about other shapes and gives no field.
- **For aero-lab-agent.** `quadratic_model` in `baseline_test.json` is the fitted model as plain
  arrays (`RidgePoly.to_dict()`), so the agent can evaluate it in NumPy and report a validated Cd
  inside the training envelope. Wiring it in is a separate change there.

## Reproduce

```bash
python scripts/precompute_forces.py    # ~0.4 s per sim; extends an existing file
python scripts/force_baseline.py       # seconds, plus ~1 min for gradient boosting
pytest tests/test_naming.py tests/test_force_model.py
```
