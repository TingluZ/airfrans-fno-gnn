# Retraining the GNN for lift and drag

The published k-NN GraphSAGE (`gnn_h32_l4_k8_lr0.001_s42`) has good field errors but
unusable forces. aero-lab-agent's validation on 20 test airfoils (its
`docs/validation/2026-12-18-gnn-vs-cfd.md`) found a mean |Cl error| of 0.25, against 0.06
for thin-airfoil theory, and Cd often negative. This page explains why, what the code now
offers to fix it, and how to run the experiments on a local CPU or on Colab.

## Why the forces are wrong

Measured on the same 20 cases (December 2026):

| finding | number | what it means |
|---|---|---|
| points within 0.001 chord of the wall | 29% of the mesh | the plain MSE is *not* dominated by the far field; the near-wall region already gets lots of weight |
| surface points | ~0.6% of the mesh | the only points lift and drag are integrated over carry almost no weight in the loss |
| how far a surface node sees after 4 k-NN hops | ~0.0001 chord | a wall node cannot know the airfoil's camber or thickness |
| Cl with GNN pressure + CFD velocity | 0.520 vs 0.518 GNN-only (case 2, CFD 0.750) | the lift error is entirely pressure |
| wall speed | 0.08-0.22 U (CFD: 0) | the viscous drag, from the velocity gradient at the wall, is 2 to 10x too high (depending on how the gradient is computed) |
| pressure drag | as low as -0.09 (CFD: +0.003 to +0.007) | it is a small difference of large pressure forces, so small pressure errors flip its sign |

Pressure is elliptic: the pressure at one point on the surface depends on the whole body.
With a receptive field of 0.0001 chord, the model can only guess it from the local position
and normal. That is why cambered airfoils lose the most lift (NACA 6608: CFD 0.47, GNN -0.06).
A loss change alone can't add information the model never sees.

### A bug in the earlier no-slip experiment

The README's no-slip penalty (`(out[surface, 0:2] ** 2).mean()`) pushed the *normalised*
output to 0. In normalised units, 0 is the dataset's mean velocity, (42.5, 9.8) m/s, so
|v| = 43.6 m/s. The README measured a wall speed of 42.4 m/s with the penalty: the penalty
did exactly what it was written to do, toward the wrong target. Physical zero is
`-target_mean / target_std`, which is what `batch.y` already holds at the wall. The penalty
now targets that (`engine.gnn_loss`), and the README's "gradient interference" explanation
should be revisited.

## What's new in the code

| flag (`scripts/train_gnn.py`) | what it does | code |
|---|---|---|
| `--surface-weight W` | loss = MSE(all points) + W * MSE(surface points). W=1 gives the 0.6% of surface points as much weight as everything else, the split AirfRANS's own baselines use | `engine.gnn_loss` |
| `--global-context D` | a PointNet-style encoder: MLP on each surface point's (x, y, nx, ny), mean- and max-pooled per airfoil, appended to every node. Every point then knows the shape | `models/gnn.py` |
| `--device cuda` | train on a GPU (Colab). The default stays `cpu` | |
| `--graph-cache DIR` | save each built graph the first time, read it after. ~20 MB per sim, ~16 GB for the training set | `graph_dataset.AirfRANSGraphDataset` |

`scripts/evaluate_gnn.py` now also reports, per run:

- **Cl and Cd**, integrated with AirfRANS's own `Simulation.force_coefficient` from the
  predicted fields and from the CFD solution (`afrans/forces.py`): MAE, Spearman rank
  correlation (does it order designs right), number of negative Cd, and the pressure vs
  viscous split of Cd.
- **wall speed / U** (no-slip says 0).
- with several `--checkpoint`s, **the seed ensemble**: the mean of the members' fields, and
  whether the Cl spread across members goes with the error (Spearman > 0 means the spread
  can flag bad answers; that is the signal aero-lab-agent's trust gate needs).
- `--split test` evaluates on the 200 test simulations instead of the validation split.

Checked against aero-lab-agent's judge on two real cases (test cases 2 and 19): CFD Cl
0.750 / 1.222 and Cd 0.0093 / 0.0132 match its table to the last digit or one off, and the
published GNN's Cl, 0.517 / 1.018, is within 0.007 of it. The GNN's viscous drag
differs more (AirfRANS computes the wall gradient on the mesh cells; aero-lab-agent fits it from
the nearest points), so compare Cd within one tool, not across them.

`scripts/export_serving.py` takes several `--checkpoint`s (a seed ensemble goes to
`members/`) and `--revision` to upload to a branch of the Hub repo.

## The experiment plan

Every step after 0 is a choice point: look at the numbers before going on.

**0. The "before" numbers** (local CPU):

```bash
python scripts/evaluate_gnn.py --split test --out forces/results_gnn_test_baseline.json
```

**1. Ablation on a subset** (4 runs, 100 training sims, 15 epochs, same as the earlier no-slip
test). Each run is about 1/7 of a full run's sims for 30% of its epochs.

```bash
for flags in "" "--surface-weight 1" "--global-context 16" "--surface-weight 1 --global-context 16"; do
  python scripts/train_gnn.py --limit 100 --epochs 15 --tag abl $flags
done
# then, for each checkpoint in data/checkpoints/*_abl.pt:
python scripts/evaluate_gnn.py --checkpoint data/checkpoints/<run>_abl.pt --limit 40 --out forces/results_<run>.json
```

`--limit 100` also limits validation to 11 sims; `--limit 40` on evaluate checks 40 val sims.
What to look at: Cl MAE and negative-Cd count first, field errors second. Expect the
global context to move Cl and the surface weight to move wall speed and viscous Cd.

**2. Full training of the winner, 3 seeds** (Colab recommended; ready-made notebook: [colab_train_forces.ipynb](../colab_train_forces.ipynb)):

```bash
for seed in 42 43 44; do
  python scripts/train_gnn.py --surface-weight 1 --global-context 16 --seed $seed \
      --device cuda --graph-cache /content/graphs
done
```

**3. Test set, single model and ensemble:**

```bash
python scripts/evaluate_gnn.py --split test --checkpoint data/checkpoints/<run>_s42.pt
python scripts/evaluate_gnn.py --split test --checkpoint data/checkpoints/<run>_s4{2,3,4}.pt \
    --out forces/results_gnn_test_ensemble.json
```

**4. Export to a branch of the Hub repo** (so aero-lab-agent, which reads `main` and can't
run the global context yet, keeps working):

```bash
python scripts/export_serving.py --out data/serving_artifacts_forces_v2 \
    --checkpoint data/checkpoints/<run>_s42.pt data/checkpoints/<run>_s43.pt data/checkpoints/<run>_s44.pt \
    --upload tingluzhang/airfrans-gnn --revision forces-v2
```

aero-lab-agent then needs its NumPy model to learn the context encoder and to read
`members/`; its `scripts/validate_gnn.py` is the final judge.

## Results so far (21 December 2026)

Step 0 (baseline, 200 test sims) and step 1 (ablation, 40 val sims) are done, on a local CPU.
Baseline on the test set: Cl MAE 0.225 (Spearman 0.944), Cd MAE 0.0664 against a mean CFD Cd of
0.0127, 85/200 negative Cd, wall speed 0.118 U. The ablation runs use 100 sims and 15 epochs,
seed 42, so they are undertrained next to the published model (50 epochs, all sims).

| run | Cl MAE | Cl Spearman | Cd MAE | negative Cd | wall speed / U |
|---|---|---|---|---|---|
| published model (same 40 val sims) | 0.219 | 0.941 | 0.070 | 14/40 | 0.122 |
| no flags | 0.261 | 0.945 | 0.148 | 30/40 | 0.282 |
| `--surface-weight 1` | 0.257 | 0.960 | 0.129 | 3/40 | 0.058 |
| `--global-context 16` | 0.450 | 0.765 | 0.104 | 30/40 | 0.175 |
| both | 0.463 | 0.876 | 0.189 | 0/40 | 0.082 |

- **Surface weight works on the wall:** wall speed 0.28 to 0.06, negative Cd 30 to 3, surface
  velocity error from about 40% to 9%. It does not fix Cl, and Cd is now too high
  (pressure +0.055 and viscous 0.083, against +0.007 and +0.007 in the CFD).
- **Global context made lift worse** (Cl MAE 0.26 to 0.45, Spearman 0.945 to 0.765), the
  opposite of the expectation above. One seed and 15 epochs, so not final.
- **Decision:** the step 2 Colab runs are on hold until the context encoder has been checked
  (input scaling, how the pooled vector is combined with node features) and a longer
  surface-weight-only run shows whether Cl needs a different fix.

### Encoder fix and rerun

The encoder check found a scaling problem: the normaliser is fit over all mesh points and
normals are 0 off the surface, so on the surface nx, ny arrive at about +-20 while y spans
about 0.5. Weight x input scale in the first encoder layer was 0.03 for y and 3.0 for the
normals, and the pooled context carried ~80% of the first SAGE layer's input while varying
only ~5% between airfoils. The encoder now standardises its inputs with surface-point
statistics and layer-normalises the pooled vector. Rerun with the same settings (`abl2`):

| run | Cl MAE | Cl Spearman | Cd MAE | negative Cd | wall speed / U | surface pressure error |
|---|---|---|---|---|---|---|
| `--surface-weight 1` (unchanged) | 0.257 | 0.960 | 0.129 | 3/40 | 0.058 | 68% |
| `--global-context 16`, before fix | 0.450 | 0.765 | 0.104 | 30/40 | 0.175 | 85% |
| `--global-context 16`, after fix | 0.458 | 0.626 | 0.077 | 31/40 | 0.186 | 89% |
| both, before fix | 0.463 | 0.876 | 0.189 | 0/40 | 0.082 | 62% |
| both, after fix | 0.272 | 0.893 | **0.080** | 4/40 | 0.068 | **47%** |

- **Context alone still hurts Cl** (0.458, Spearman 0.626). Its train loss improved
  (0.355 to 0.313, against 0.282 without flags), so it optimises better, but it does not
  give better lift.
- **Both flags, after the fix, is the best run for drag and surface pressure:** Cd MAE 0.080
  (surface weight alone: 0.129), surface pressure error 47% (published model: 64%), and the
  mean pressure drag is now about right (+0.0050 against +0.0068 in CFD; surface weight
  alone: +0.055).
- **Cl did not improve:** 0.272, against 0.257 with surface weight alone and 0.219 for the
  published model. Lower surface pressure error did not turn into better lift at this budget.
- **Viscous drag is now the dominant Cd error:** 0.077 against 0.007 in CFD (11x), with the
  wall speed still 0.07 U instead of 0.
- Still one seed and 15 epochs on 100 sims: differences of a few hundredths in Cl MAE are
  within what a second seed could change.

### Longer runs: 300 sims, 50 epochs (22 December 2026)

Surface weight alone against both flags (fixed encoder), 300 train sims, 50 epochs, seed 42,
trained in parallel on a local CPU (~7 h), evaluated on the same 40 val sims as above.

| run | Cl MAE | Cl Spearman | Cd MAE | negative Cd | wall speed / U | surface pressure error | pressure error, all points |
|---|---|---|---|---|---|---|---|
| published model (all sims, 50 epochs) | 0.219 | 0.941 | 0.070 | 14/40 | 0.122 | 64% | 60% |
| `--surface-weight 1` | 0.147 | 0.966 | 0.058 | 21/40 | 0.051 | 63% | 87% |
| both | **0.097** | **0.982** | **0.023** | 12/40 | 0.035 | **18%** | 58% |

Mean Cd split, predicted against CFD: pressure +0.0010 vs +0.0068 and viscous +0.0079 vs
+0.0069 with both flags; pressure -0.0304 and viscous +0.0065 with surface weight alone.

- **The global context works once trained long enough.** At 15 epochs on 100 sims it made Cl
  worse; at 50 epochs on 300 sims it gives the best result on every force metric: Cl MAE
  halved against surface weight alone and more than halved against the published model,
  surface pressure error from 63% to 18%. The short ablation was misleading for the component
  that needs the most training. Its val loss was still falling at epoch 49 (0.407), while the
  surface-weight-only run had levelled off around epoch 45.
- **Viscous drag is now right on average** in both runs (0.0079 and 0.0065 against 0.0069).
  *Corrected by the test-set results below: these means hide cases of both signs, and the
  viscous drag is negative in 19 to 121 of 200 test cases depending on the seed.*
- **Pressure drag is still the weak point:** with both flags its mean is +0.0010 against
  +0.0068, and 12 of 40 cases still have negative Cd. A small difference of large pressure
  forces, so it needs the surface pressure more accurate still.
- Caveats: one seed; the 40 evaluation sims include the 33 used to pick the checkpoint
  (as in the ablation); the published model saw all sims.
- **Decision:** go ahead with step 2 (both flags, all sims, 3 seeds, on Colab), and train
  longer than 50 epochs or check that the val loss has flattened.

### Full training, test set (23 December 2026)

Both flags, all training sims, 50 epochs, seeds 42, 43, 44 on a Colab T4 (~1.5–2 h per seed),
best epochs 44–45. Evaluated on the 200 test sims on a local CPU (`--device cpu`: the checkpoints
record `cuda`).

| | Cl MAE | Cl Spearman | Cd MAE | Cd Spearman | negative Cd | wall speed / U | pressure error, all / surface |
|---|---|---|---|---|---|---|---|
| published model | 0.225 | 0.944 | 0.066 | -0.65 | 85 | 0.118 | 57% / 54% |
| seed 42 | 0.104 | 0.974 | 0.036 | -0.24 | 133 | 0.039 | 46% / 15% |
| seed 43 | 0.127 | 0.956 | 0.018 | -0.04 | 57 | 0.025 | 44% / 16% |
| seed 44 | 0.096 | 0.980 | 0.019 | -0.25 | 67 | 0.033 | 45% / 14% |
| ensemble (mean of fields) | **0.086** | **0.980** | **0.018** | -0.21 | 82 | 0.020 | **34% / 11%** |

Mean Cd split, predicted against CFD (pressure / viscous, CFD +0.0056 / +0.0070): seed 42
-0.0063 / -0.0088, seed 43 -0.0044 / +0.0157, seed 44 +0.0020 / +0.0029, ensemble
-0.0029 / +0.0033.

- **Lift: fixed.** The ensemble's Cl MAE is 0.086 against 0.225 for the published model,
  and every field improved too (pressure over all points 57% to 34%). The Cl error does not
  depend on the angle of attack (Spearman -0.07), unlike the field errors before.
- **The seed spread is a usable trust signal.** Spearman 0.41 between the Cl spread (max - min
  over members) and the ensemble's Cl error. 14 of the 18 cases with a Cl error above 0.2 are
  in the 20% with the largest spread. Keeping the 80% / 70% with the lowest spread gives a Cl
  MAE of 0.063 / 0.055, and a worst error of 0.56 / 0.26 (all cases: 0.67).
- **Drag: not fixed.** The Cd ranking is still wrong (Spearman -0.21 for the ensemble), and
  82 of 200 cases have negative Cd: 77 of these have negative pressure drag, 43 negative
  viscous drag.
- **Viscous drag is unstable across seeds:** negative in 121, 19 and 84 of 200 cases for
  seeds 42, 43, 44. The wall speed is small (0.02–0.04 U) but its direction is not reliable,
  and the wall shear follows the direction. The 300-sim run's "viscous drag is right" was the
  mean of values with both signs.
- **Pressure drag is still too low on average** (ensemble -0.0029 against +0.0056).

**Next:** export the ensemble to the Hub's `forces-v2` branch (step 4) for lift, with the
spread as the trust gate. For drag, the open question is the wall: a no-slip term with the
corrected target, or predicting the wall shear directly instead of differentiating a
near-zero velocity.

### Published (23 December 2026)

Step 4 is done. Seeds 44 (`model.pt`, the best single seed), 42 and 43 (`members/`) are on the
Hub's `forces-v2` branch, with the model card note in `docs/model_cards/forces-v2.md`; `main`
and the live API are unchanged. aero-lab-agent now runs this model: it re-implemented the shape
encoder in NumPy (matching PyTorch to 1e-5) and found one morph issue that only this model is
sensitive to. Its trailing-edge normal was one-sided where AirfRANS uses the bisector of the two
neighbours, and since the encoder max-pools over the surface, that one point doubled the Cl error
on morphed meshes. With that fixed, its validation on 20 test cases gives a mean |Cl error| of
0.094 (was 0.246; thin-airfoil theory 0.063).

## Running on Colab

A T4 runtime is enough: the model is tiny, so the GPU mostly waits on data loading. That is
what `--graph-cache` is for: epoch 1 builds and saves the graphs (~1 s each), later epochs only
read them. Time the first two epochs before committing to 50 epochs x 3 seeds.

```python
# 1. code
!git clone https://github.com/TingluZ/airfrans-fno-gnn.git
%cd airfrans-fno-gnn
!pip -q install torch_geometric airfrans huggingface_hub
!pip -q install --no-deps -e .

# 2. data: AirfRANS (~9 GB download) and the training normaliser (same file the API uses)
import airfrans as af
af.dataset.download(root="data", file_name="Dataset", unzip=True, OpenFOAM=False)
from huggingface_hub import hf_hub_download
import shutil, os
os.makedirs("data/cache", exist_ok=True)
shutil.copy(hf_hub_download("tingluzhang/airfrans-gnn", "normaliser.npz"), "data/cache/normaliser.npz")

# 3. keep checkpoints on Drive, so a disconnect doesn't lose them
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/airfrans-ckpt && rm -rf data/checkpoints && ln -s /content/drive/MyDrive/airfrans-ckpt data/checkpoints

# 4. smoke test, then the real runs from step 2 above
!python scripts/train_gnn.py --limit 20 --epochs 2 --device cuda --graph-cache /content/graphs \
    --surface-weight 1 --global-context 16
```

Check that `data/Dataset/manifest.json` exists after the download (`splits.simulation_names`
reads it). The graph cache stays on the Colab disk, not Drive: it is too big for Drive and
fast to rebuild.

## Running locally (CPU)

Same commands without `--device cuda`. The published run took ~8 h for 50 epochs on CPU;
`--graph-cache data/graph_cache` saves the k-NN rebuild after epoch 1 (needs ~16 GB free).
The global context adds ~2.4k parameters, so the per-epoch cost should barely change.
