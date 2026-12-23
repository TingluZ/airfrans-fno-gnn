Trained for lift and drag: an extra MSE term on the surface points (`--surface-weight 1`) and a
pooled airfoil-shape context (`--global-context 16`), all AirfRANS training simulations, 50 epochs.
`model.pt` is seed 44, the best single seed; `members/` holds seeds 44, 42 and 43.

On the 200 AirfRANS test simulations (Cl and Cd integrated from the predicted fields with
AirfRANS's own force code, compared with the same integral of the CFD solution):

| | Cl MAE | Cl Spearman | Cd MAE | negative Cd | pressure error (all points / surface) |
|---|---:|---:|---:|---:|---:|
| previous model (`main`) | 0.225 | 0.944 | 0.066 | 85 / 200 | 57% / 54% |
| this model, seed 44 | 0.096 | 0.980 | 0.019 | 67 / 200 | 45% / 14% |
| 3-seed ensemble (mean of fields) | 0.086 | 0.980 | 0.018 | 82 / 200 | 34% / 11% |

- **Lift is usable.** The spread of Cl across the three members flags bad answers: Spearman 0.41
  between spread and error, and 14 of the 18 cases with a Cl error above 0.2 are in the 20% with
  the largest spread.
- **Drag is not reliable.** The Cd ranking is wrong (Spearman -0.21 for the ensemble) and the
  viscous drag changes sign between seeds. Don't use Cd from this model for decisions.

Running it needs the surface mask (`surface=` in `afrans.inference.predict`): the shape context is
pooled over the surface points. The encoder's input statistics are stored in `model.pt`.
