# AirfRANS surrogate: FNO vs GNN

> **Work in progress.** Part 1, the FNO vs GNN comparison, is complete. Part 2, retraining the
> GNN for lift and drag, has fixed lift; drag is still open.

Comparing a Fourier Neural Operator against a graph neural network (GraphSAGE)
as surrogate models for steady-state RANS airfoil aerodynamics.

**[Explore the results interactively →](https://tingluz.github.io/tinglu-portfolio/projects/airfrans-fno-gnn/)**
Compare CFD, FNO and GNN predictions on any of the 200 test airfoils, zoom into the
boundary layer, and see per-case errors, on [my portfolio site](https://tingluz.github.io/tinglu-portfolio/).

## Progress so far

- **Done:** the FNO vs GNN comparison (the GNN wins every channel); the GNN retrained for lift
  and drag (surface loss and a global shape context, 3 seeds); a live what-if API on Cloud Run;
  the retrained model published on the Hugging Face Hub, where the
  [aero-lab-agent](https://github.com/TingluZ/aero-lab-agent) CFD agent uses it.
- **Improved:** on the 200 test airfoils, the error in the lift coefficient fell from
  Cl MAE 0.225 to 0.086 (3-seed ensemble), the surface pressure error from 54% to 11%, and every
  predicted field got better. The spread between seeds flags the bad lift predictions.
- **Still to improve:** drag. The Cd ranking is wrong and the viscous drag changes sign between
  seeds (82 of 200 test cases have negative Cd). A scalar model on the airfoil parameters alone
  gets Cd within 0.0006 (Spearman 0.97), which is now the bar the GNN has to reach. Also: calibrating the uncertainty, and moving
  the live API to the retrained model once drag is fixed.

Contents: [Part 1 · FNO vs GNN](#part-1--original-work-fno-vs-gnn) ·
[Part 2 · Lift and drag](#part-2--retraining-the-gnn-for-lift-and-drag) ·
[Part 3 · Deployment and tooling](#part-3--deployment-and-tooling) ·
[Part 4 · Limitations and future work](#part-4--limitations-and-future-work) ·
[Quick start](#quick-start) · [Repository structure](#repository-structure)

---

## Part 1 · Original work: FNO vs GNN

### Problem statement

The traditional way of quantifying flow fields is computational simulation. During my Master's, I used Ansys Fluent to simulate building environment, airplane cabin, human respiration, etc. Sometimes the model could have millions of meshes, and the whole simulation might take several days. If I wanted to change any parameter or boundary condition, I needed to go through the time-consuming process again. The computational simulation is important as it is based on real Physics, however, when we have enough data from the simulations, we could leverage the strength of data driven models. Once those models are trained, it takes much less time to do a new prediction with new inputs. This project is aiming to predict pressure and velocity fields around an airfoil directly from
geometry + flow conditions, skipping the iterative CFD solve.

### Dataset

This project use AirfRANS (Bonnet et al., 2022) dataset, a dataset for studying two-dimentional incompressible steady-state Reynolds-Averaged Navier-Stokes equations over airfoils at a sub-sonic regime and for different angles of attack. There are 800 samples for the training set and 200 samples for the test set. The features (inputs) are: x and y coordinate of mesh points, x and y component of inlet velocity, distance to airfoil and normal x, y component. The targets (outputs) are: x and y component of velocity, pressure and turbulent viscosity.

Source: 

https://github.com/Extrality/AirfRANS

https://arxiv.org/abs/2212.07564

### Method

**FNO** — interpolates node features onto a regular grid, applies
Fourier layers (spectral convolution in truncated Fourier space), then projects
back to output channels.

**GNN** — a 4-layer GraphSAGE stack (PyTorch Geometric `SAGEConv`, 32 hidden channels,
~5k parameters) with one node per mesh point. In the
results below, each node is connected to its 8 nearest neighbours (k-NN). Edges carry
connectivity only, no edge features.

The graph can alternatively be built from the real CFD mesh (`--graph mesh`): AirfRANS
meshes are all-quadrilateral, so the edges are the four sides of every cell
(~725k directed edges per simulation vs. ~1.65M for k-NN, and about half the training time: ~3-4 h vs. ~8 h on CPU).
Its results are in the graph ablation below.

### Results

All numbers below are from the AirfRANS test set.  Validation-set numbers were checked against these and matched within a few percentage points across every channel, confirming the tuning process didn't overfit to val.

**Model summary**

| Model | Parameters | Training time (50 epochs) | Inference time (ms/sim) |
|-------|-----------:|---------------------------:|-------------------------:|
| FNO   | 4.34M      | ~35 min (MPS)              | ~1856 ms                 |
| GNN (SAGE, k-NN) | 5k  | ~8.2 hrs (CPU)             | ~707 ms                  |

FNO trains far faster but infers slower — its inference cost is dominated
by Delaunay triangulation and grid interpolation over ~180k mesh points. 
GNN's training is the expensive side as a k-NN graph is rebuilt every epoch, every simulation,
but inference is cheaper: a smaller model plus a faster k-NN build.

**Point-space error, by target channel**

| Target   | FNO (all points) | GNN (all points) | FNO (surface) | GNN (surface) |
|----------|------------------:|------------------:|---------------:|---------------:|
| vx       | 36.8%             | 22.1%             | 115.5%         | 19.0%          |
| vy       | 60.2%             | 37.9%             | 66.7%          | 19.4%          |
| pressure | 85.1%             | 56.7%             | 80.5%          | 53.7%          |
| nu_t     | 61.1%             | 49.5%             | 53.6%          | 19.4%          |

*(GNN = SAGEConv on the k-NN graph. All-points columns are relative L2, ‖pred − true‖ / ‖true‖ per simulation,
averaged over simulations. Surface columns are surface RMSE divided by the channel's training-set std
(`ref_norm` in `metrics.relative_l2`): velocity and `nu_t` are exactly zero at the wall, so a relative L2
there would divide by zero. The density-loss and graph-ablation tables below use the same two metrics.)*

GNN wins every channel, both over all points and at the surface — especially at the surface
, where FNO's fixed-resolution grid structurally cannot
resolve the boundary layer. Pressure is the hardest channel for both models; its error
distribution is heavy-tailed (a handful of high-angle-of-attack
simulations dominate the mean — see `comparison.ipynb`), not uniformly
poor across the test set.

These are the originally published models. The GNN retrained for lift and drag in
[Part 2](#part-2--retraining-the-gnn-for-lift-and-drag) is better on every channel.

### Discussion

FNO requires interpolating features from points to a regular grid, then interpolating
the grid output back to points. This point-grid-point transformation introduces an error
floor: even with a perfect model, no amount of training can push the error below what this
round trip alone costs. I measured this directly, before training any model, by round-tripping
the true fields through the grid and back:

| Grid res  | vx (all pts) | pressure (all pts) | vx (surface) | pressure (surface) |
|-----------|-------------:|--------------------:|--------------:|---------------------:|
| 128×64    | 49.3%        | 26.1%                | 117.9%        | 62.3%                 |
| 256×128   | 32.3%        | 13.0%                | 100.7%        | 34.3%                 |
| 512×256   | 22.1%        | 10.2%                |  81.0%        | 30.2%                 |

*(relative MAE / std, averaged over 3 training simulations. This is a different metric from the result tables,
so compare how it changes with resolution rather than its values against the model errors.)*

256×128 was chosen because it's the point of diminishing returns: 128×64→256×128 roughly
halves the error, but 256×128→512×256 costs 4× the disk space for a much smaller gain.
More importantly, the **surface** floor barely moves with resolution at all. `n_modes=(32, 64)` was chosen to match the
grid's 2:1 aspect ratio, so the FNO resolves the same physical wavelength in both directions.

Also, the regular grid makes FNO struggle at the surface. During CFD simulation, the mesh needs to be much denser near the surface than far field, in order to better simulate the complex boundary layer. When interpolating these mesh points into a regular grid, there is more information lost near the surface. While there is a trade-off on the grid resolution, as discussed before, we also need to consider the importance of the grid cells near the surface. Therefore a density-weighted loss is introduced, weighting each grid cell's contribution
to the training loss by how many real mesh points map into it. Measured on the validation
split, before vs. after:

| Target   | all pts (before) | all pts (after) | surface (before) | surface (after) |
|----------|------------------:|------------------:|--------------------:|-------------------:|
| vx       | 43.6%             | 37.7%             | 126.3%              | 117.8%             |
| vy       | 79.3%             | 63.0%             | 32.0%               | 62.7%              |
| pressure | 78.4%             | 85.2%             | 94.0%               | 86.7%              |
| nu_t     | 64.7%             | 58.1%             | 55.1%               | 53.0%              |

Three of four channels improved. Pressure got slightly worse overall despite improving at
the surface, and `vy` at the surface got clearly worse even though its own all-points number
improved. A single shared weight map applied identically across all four output channels
can't selectively help one channel without affecting how the others are learned through the
same underlying grid representation.

**Graph ablation (SAGE on k-NN vs. SAGE on the real mesh).** Same model, only the edges differ. Relative L2 error on the 80 validation simulations
(mean over simulations):

| Target   | all pts, k-NN | all pts, mesh | surface, k-NN | surface, mesh |
|----------|--------------:|--------------:|--------------:|--------------:|
| vx       | 22.4%         | 25.3%         | 18.8%         | 19.9%         |
| vy       | 38.2%         | 43.1%         | 19.7%         | 17.7%         |
| pressure | 58.8%         | 63.2%         | 60.7%         | 64.8%         |
| nu_t     | 47.1%         | 50.1%         | 19.3%         | 13.3%         |

Best validation loss was 0.274 (k-NN) vs. 0.294 (mesh). The real mesh is not better
overall. It is 3 to 5 points worse on every all-points channel and on surface pressure,
and better on surface `vy` and especially surface `nu_t`. Since the mesh graph has
about 2.3x fewer edges and a degree of 4 rather than 8, one plausible reason is its
smaller receptive field with only 4 layers, but I did not test that. These are single runs
with one seed, and the per-simulation spread (e.g. +/-6% on `vx`) is comparable to several
of the gaps, so only the larger ones (surface `nu_t`, all-points `vy`) should be read as signal.

Compared with FNO, GNN's nodes are the mesh points themselves, there is no need for a point-grid-point transformation, so GNN wins mechanistically, and this can clearly be seen from the L2 error comparison. But GNN took about 14x longer to train (8.2 h on CPU vs. 35 min on MPS, so not the same hardware). Nonetheless, GNN also struggles on pressure prediction, correlated with angle of attack. The challenge is in physics, not model architecture.

*Update: [Part 2](#part-2--retraining-the-gnn-for-lift-and-drag) revisits this. Weighting the
surface in the loss and giving every node the airfoil's shape cut the GNN's pressure error from
57% to 34% over all points.*

Therefore I also tried adding a physics constraint directly: a no-slip penalty on GNN
training, penalising predicted velocity at surface nodes (which is exactly zero by the
no-slip boundary condition). Measured directly at the metric this penalty targets, after
15 epochs on a 100-simulation subset:

| | mean \|v\| at the wall (m/s) | surface vx, vy MSE |
|---|---:|---:|
| without penalty | 17.4 | 213.6 |
| with penalty (weight 0.1) | 42.4 | 910.6 |

The penalty made the targeted quantity more than twice as bad, and a sweep of
weights (0.1 to 100) showed held-out accuracy degrading as the weight
increased, and the largest weight visibly failing to improve between epochs.

**Why: the penalty had the wrong target.** It was written as `(out[surface, 0:2] ** 2).mean()`,
which pushes the model's *normalised* output to 0. But the model works in normalised units,
where 0 means the training mean, not zero: the mean velocity is (42.5, 9.8) m/s, so
normalised 0 is |v| = 43.6 m/s. The 42.4 m/s measured with the penalty is that value: the
penalty did exactly what it was written to do, toward the wrong target. Physical zero is
`-target_mean / target_std` in normalised units, which is what the training target already
holds at the wall. The penalty now penalises the distance to that (`engine.gnn_loss`),
and has not been re-run yet. I had first explained the result as gradient interference
between the four channels sharing one network. The bug explains the measured wall speed
directly, so that explanation is not needed.

The penalty was not used in the final GNN.

---

## Part 2 · Retraining the GNN for lift and drag

### Why the forces were wrong

Good field errors did not give usable forces. Integrating the GNN's predicted fields
over the surface, on the 200 test simulations:

| | GNN | CFD |
|---|---:|---:|
| Cl MAE (Spearman with CFD) | 0.225 (0.944) | |
| mean Cd | 0.066 MAE | 0.0127 |
| simulations with negative Cd | 85 / 200 | 0 |
| wall speed / U | 0.118 | 0 |

Two causes. Surface points are about 0.6% of the mesh, so the points lift and drag are
integrated over carry almost no weight in the loss. And after 4 k-NN hops a surface node
sees only about 1e-4 chord around itself, so it cannot know the airfoil's camber or
thickness, while surface pressure depends on the whole shape.

### What was added

Two options in `train_gnn.py`:

- `--surface-weight W`: loss = MSE(all points) + W × MSE(surface points), so the points the
  forces are integrated over carry real weight.
- `--global-context D`: a PointNet-style encoder. An MLP on each surface point's (x, y, nx, ny),
  mean- and max-pooled over the airfoil, gives one vector that is appended to every node, so
  every node knows the shape.

`evaluate_gnn.py` integrates Cl and Cd from the predicted fields with AirfRANS's own force code,
and compares them with the same integral of the CFD solution.

### Ablation, and a scaling bug in the encoder

A first ablation (100 simulations, 15 epochs, 40 validation simulations) found that the surface
weight fixes the wall (wall speed 0.28 to 0.06 U, negative Cd 30 to 3 of 40) but not Cl, and
that the global context made Cl worse (MAE 0.26 to 0.45). Diagnosing the encoder showed a scaling
problem: the normaliser is fit over all mesh points, and normals are zero off the surface, so on
the surface the normalised normals reach about ±20 while y spans about 0.5. The encoder saw
almost only the normals, and its output dominated the first SAGE layer. The encoder now
standardises its inputs with surface-point statistics and layer-normalises its output.

### Longer training

At 15 epochs this still did not improve Cl, but trained for 50 epochs on 300 simulations, both
options together give the best forces, on the same 40 validation simulations:

| | Cl MAE | Cd MAE | negative Cd | surface pressure error |
|---|---:|---:|---:|---:|
| published GNN | 0.219 | 0.070 | 14 / 40 | 64% |
| surface weight only | 0.147 | 0.058 | 21 / 40 | 63% |
| surface weight + global context | 0.097 | 0.023 | 12 / 40 | 18% |

The short ablation was misleading: the component that most needed training looked harmful
after 15 epochs.

### Full training, test set

Both options, all training simulations, 50 epochs, 3 seeds (Colab T4,
`colab_train_forces.ipynb`), on the 200 test simulations:

| | Cl MAE | Cl Spearman | Cd MAE | negative Cd | pressure error (all / surface) |
|---|---:|---:|---:|---:|---:|
| published GNN | 0.225 | 0.944 | 0.066 | 85 / 200 | 57% / 54% |
| new GNN, single seeds | 0.096–0.127 | 0.956–0.980 | 0.018–0.036 | 57–133 / 200 | 44–46% / 14–16% |
| new GNN, 3-seed ensemble | 0.086 | 0.980 | 0.018 | 82 / 200 | 34% / 11% |

Every field improved too (3-seed ensemble; the published GNN's numbers are in Part 1):

| Target | all points | surface |
|----------|----------:|--------:|
| vx       | 18.6%     | 3.6%    |
| vy       | 28.9%     | 3.1%    |
| pressure | 34.3%     | 11.4%   |
| nu_t     | 40.3%     | 2.1%    |

**Lift is now usable.** The ensemble's Cl error is less than 40% of the published model's, and
the seed spread flags bad answers: Spearman 0.41 between spread and error; 14 of the 18 cases
with a Cl error above 0.2 are in the 20% with the largest spread, and dropping that 20% brings
the Cl MAE to 0.063.

**Drag is not.** The Cd ranking is still wrong (Spearman −0.21), and the viscous drag changes
sign from seed to seed (negative in 121, 19 and 84 of 200 cases), because the wall speed is now
small (0.02–0.04 U) but its direction is not reliable. Pressure drag is still too low on average.

Plan, all numbers and commands: [docs/retrain-for-forces.md](docs/retrain-for-forces.md).

### A scalar baseline for drag

How good could the drag be? A model that never sees a field answers that: each case is
described by the 9 numbers in its name (angle, NACA parameters, Reynolds number), and a ridge
regression on those numbers and their pairwise products predicts each coefficient. Fitted on the
800 training simulations (ridge strength chosen by 5-fold cross-validation there), scored once on
the 200 test simulations:

| | Cd MAE | Cd Spearman | negative Cd | Cl MAE | Cl Spearman |
|---|---:|---:|---:|---:|---:|
| predict the training mean | 0.0034 | – | 0 | 0.498 | – |
| linear | 0.0010 | 0.944 | 0 | 0.072 | 0.985 |
| **quadratic** | **0.0006** | **0.969** | **0** | **0.033** | **0.996** |
| gradient-boosted trees | 0.0006 | 0.957 | 0 | 0.035 | 0.996 |
| GNN, 3-seed ensemble (above) | 0.0178 | −0.209 | 82 | 0.086 | 0.980 |

The GNN's drag is five times worse than predicting the mean, and the quadratic model is about
30 times better than the GNN. Its error is 5% of the mean Cd, largest above 10° and on thin
airfoils, where the flow starts to separate. Boosted trees do no better, so the quadratic is not
missing structure.

This does not make the GNN pointless: the scalar model only works for NACA shapes described by
those parameters, and it gives no flow field. It sets the bar for the field route (predict the
wall shear, learn the pressure as a correction to a panel method, then a Cd loss), and it is a
validated drag number for [aero-lab-agent](https://github.com/TingluZ/aero-lab-agent) inside the
training envelope. Details: [docs/force-baseline.md](docs/force-baseline.md).

---

## Part 3 · Deployment and tooling

### Live API on Google Cloud Run

The published k-NN GNN (Part 1) runs as a "what-if" API: pick one of 20 test airfoils, change the
angle of attack or inflow speed, and get the predicted fields back. AirfRANS sets
the angle of attack through the inflow direction rather than by rotating the
airfoil, so the same mesh with new inlet features is a valid input. Inputs outside
the training ranges (-5 to 15 degrees, Reynolds 2 to 6 million) are rejected.

```
GitHub (push / PR) ──► Actions CI: pytest, docker build, smoke test
                            │ on main, if green
                            ▼
Hugging Face Hub ──► deploy.yml: image + artifacts ──► Artifact Registry
model.pt, normaliser,                                        │
20 test cases                                                ▼
                     portfolio site ──► Cloud Run (FastAPI + GNN, scales to zero)
                                        GET /cases, POST /predict, /docs
```

- `src/afrans/inference.py`: inference from plain arrays, so the API needs neither the
  dataset nor the `airfrans` package. Training still goes through `build_graph`, which
  shares `node_features()` and `knn_edges()` with it.
- `scripts/export_serving.py`: run once where the checkpoint and dataset live; writes the
  weights, normaliser and cases, checks the serving path against the evaluation path,
  and with `--upload` pushes them to a Hugging Face model repo.
- `serve/app.py`: FastAPI app; loads the model once at startup, caches each airfoil's
  k-NN graph (it depends only on the mesh), validates inputs with Pydantic.
- `Dockerfile`: CPU-only torch, runs as an unprivileged user on port 7860. Without
  artifacts in the image it downloads them from the Hub at startup.
- `.github/workflows/ci.yml`: tests plus a container smoke test on synthetic
  artifacts, on every push and PR. `deploy.yml`: after CI passes on `main`, bakes the
  Hub artifacts into the image, pushes it to Artifact Registry and deploys a new Cloud
  Run revision (1 vCPU, 2 GiB, 0 to 2 instances). It signs in to Google Cloud through
  Workload Identity Federation, so no key is stored in GitHub; it needs the repository
  variables `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER` and `GCP_DEPLOY_SA`.

```bash
pip install -r serve/requirements.txt && pip install --no-deps -e .
python scripts/export_serving.py --out data/serving_artifacts     # add --upload tingluzhang/airfrans-gnn
ARTIFACT_DIR=data/serving_artifacts uvicorn serve.app:app --port 7860  # then open localhost:7860/docs
```

### Models on the Hugging Face Hub

[tingluzhang/airfrans-gnn](https://huggingface.co/tingluzhang/airfrans-gnn) has two branches:

| branch | model | used by |
|---|---|---|
| `main` | the published GNN (Part 1) | the Cloud Run API |
| `forces-v2` | the GNN retrained for lift and drag (Part 2): seed 44 as `model.pt`, all 3 seeds in `members/` | [aero-lab-agent](https://github.com/TingluZ/aero-lab-agent) |

`forces-v2` stays off `main` until drag is fixed, so the live API keeps a model whose behaviour is
known. Its model card (from `docs/model_cards/forces-v2.md`) lists the test-set numbers and the
drag caveat. aero-lab-agent runs the model in NumPy, including the shape encoder; on its 20
validation cases the mean |Cl error| fell from 0.25 to 0.09.

### Interactive explorer

`scripts/export_web.py` writes test-set predictions of the FNO and the published GNN as static
files for the explorer on the portfolio site (link at the top).

---

## Part 4 · Limitations and future work

### Limitations

**Across the project**

- **Single train/val/test split, no cross-validation.** Most reported numbers are single-seed
  point estimates with no error bars. Only the retrained GNN has 3 seeds, and its spread is
  not small: Cl MAE 0.096 to 0.127, negative Cd in 57 to 133 of 200 test cases.
- **Limited hyperparameter search.** Grid resolution was chosen from a small, quick sweep
  on 3 simulations; neither model's architecture hyperparameters (hidden channels, depth,
  learning rate) were swept systematically.

**Part 1 · FNO vs GNN**

- **The headline GNN uses a k-NN graph (k=8), not the true mesh connectivity.** The
  mesh-graph variant (`--graph mesh`) was trained and gave similar overall accuracy (see the
  graph ablation), but with a single seed and no depth sweep, so the effect of the graph
  choice is only roughly measured.
- **No edge features.** The GNN uses bare connectivity only, no relative position or
  distance on edges.
- **The no-slip penalty experiment above used the wrong target** (normalised zero, i.e. the
  mean velocity). The corrected penalty has not been re-run, and it was never tried on the FNO.

**Part 2 · Lift and drag**

- **Little uncertainty quantification.** The FNO and the published GNN produce point
  predictions only. The retrained GNN's seed spread in Cl flags its bad lift predictions
  (Spearman 0.41 with the error), but it has not been calibrated or checked for the fields.
- **Drag is not usable yet.** The retrained GNN predicts lift well (ensemble Cl MAE 0.086 on
  the test set), but its Cd ranking is wrong and 82 of 200 test cases have negative Cd; see
  [Part 2](#full-training-test-set). The published GNN's lift was not usable either
  (Cl MAE 0.225).

### Future work

**Models**

- A geometry-aware FNO variant (GeoFNO, U-FNO) to close the grid-representation gap
  directly, rather than working around it with a density-weighted loss.
- Add edge features (relative position, distance) and edge/node update blocks on the mesh
  graph for a MeshGraphNet-faithful model, keeping the two SAGEConv models as baselines.
  The mesh graph has a smaller receptive field than k-NN, so this likely needs more
  message-passing blocks than the current 4.
- Per-channel loss weighting, rather than one weight map/penalty shared identically across
  all four outputs, to avoid the cross-channel interference seen in the density-weighted
  FNO (`vy` regression).

**Physics and forces**

- Fix drag at the wall: predict the wall shear directly instead of differentiating a near-zero
  velocity (`--wall-shear-weight`: friction drag now right in sign and level), learn the
  pressure as a correction to a panel method (`--panel-pressure`, pilot pending), then add a Cd
  loss. Progress and results: [docs/drag-field-model.md](docs/drag-field-model.md). The scalar baseline (Part 2) is the bar:
  Cd MAE 0.0006 on the test set.
- Re-run the no-slip experiment with the corrected target, as a properly scoped constraint
  experiment (no-slip or divergence-free): full-scale
  training, a wider weight sweep, and a warmup schedule that introduces the penalty only
  after the main objective has stabilised.
- Investigate the angle-of-attack correlation further — e.g. reweighted sampling of
  high-AoA simulations during training, since that's the identified driver of the
  pressure-prediction difficulty shared by both models.

**Trust and generalisation**

- Uncertainty quantification beyond the Cl spread: calibrate the seed spread, extend it to
  the fields and Cd, and serve it with each prediction as a trust signal.
- Evaluate on airfoil shapes genuinely outside the training distribution, not just a
  held-out split of the same shape family.
- Use the seed ensemble in aero-lab-agent's trust gate, and move the live API to the
  retrained model once drag is fixed.

---

## Quick start

```bash
pip install -e .

# build the FNO's grid cache + normaliser (run once, ~38 min)
python scripts/build_cache.py

# Part 1: train both baselines
python scripts/train.py          # FNO, ~35 min on MPS
python scripts/train_gnn.py      # GNN (SAGE on k-NN), ~8 hrs on CPU
python scripts/train_gnn.py --graph mesh   # same model on the real mesh graph, ~3-4 hrs on CPU

# evaluate against the held-out val split (writes data/results/original/)
python scripts/evaluate.py
python scripts/evaluate_gnn.py             # add --graph mesh for the mesh variant

# head-to-head comparison, training curves, qualitative plots
jupyter notebook comparison.ipynb

# final numbers on the true held-out test set (run once)
jupyter notebook run_testset.ipynb

# Part 2: the force-aware GNN (or colab_train_forces.ipynb on a GPU), then its test-set Cl/Cd
python scripts/train_gnn.py --surface-weight 1 --global-context 16 --seed 42
python scripts/evaluate_gnn.py --split test \
    --checkpoint data/checkpoints/gnn_h32_l4_k8_gc16_lr0.001_s42_sw1.pt --out forces/results_s42.json

# scalar drag baseline: CFD coefficients for every sim (once, ~6 min), then fit and score
python scripts/precompute_forces.py
python scripts/force_baseline.py

# export test-set predictions for the web explorer on the portfolio site
python scripts/export_web.py --out ../tinglu-portfolio/public/data/airfrans

# run the test suite
pytest tests/
```

## Repository structure

```
airfrans-fno-gnn/
├── src/afrans/              # the package
│   ├── config.py            # single source of truth: paths, column layout, GridConfig/TrainConfig
│   ├── splits.py            # train/val split + simulation name lookup
│   ├── interpolate.py       # point <-> grid interpolation (FNO)
│   ├── cache.py             # FNO grid cache + density-weight-map construction
│   ├── grid_dataset.py      # FNO's Dataset (from_cache / from_dataset)
│   ├── graph_dataset.py     # GNN graph construction (k-NN or real mesh connectivity)
│   ├── normalise.py         # Normaliser + streaming RunningStats
│   ├── metrics.py           # point-space relative L2
│   ├── forces.py            # Cl, Cd from predicted fields (AirfRANS's own force code)
│   ├── naming.py            # case parameters (angle, NACA shape, Re) from a simulation name
│   ├── force_model.py       # scalar Cl/Cd model: ridge on those parameters, plain NumPy
│   ├── panel.py             # Hess-Smith panel method: potential-flow Cp on and around the airfoil
│   ├── engine.py            # train/val loops, checkpointing, both models
│   ├── web_export.py        # cropping, sampling and binary encoding for the web explorer
│   ├── inference.py         # GNN inference from arrays (what the API uses)
│   ├── serving.py           # on-disk layout of the API's artifacts + a synthetic test fixture
│   └── models/
│       ├── fno.py
│       └── gnn.py           # GraphSAGE + the optional surface-shape encoder
├── scripts/
│   ├── build_cache.py       # build the FNO's grid cache (once per resolution)
│   ├── train.py             # train the FNO
│   ├── train_gnn.py         # train the GNN (--surface-weight, --global-context, --wall-shear-weight)
│   ├── evaluate.py          # FNO point-space evaluation
│   ├── evaluate_gnn.py      # GNN fields + Cl/Cd, single model or seed ensemble
│   ├── precompute_forces.py # CFD Cl/Cd of every simulation -> data/results/forces/cfd_coefficients.json
│   ├── force_baseline.py    # scalar Cl/Cd baselines vs the GNN on the test set
│   ├── export_web.py        # test-set predictions -> static files for the portfolio explorer
│   └── export_serving.py    # weights + 20 test cases -> Hugging Face Hub, for the API and the agent
├── serve/                   # FastAPI app and its pinned requirements
├── Dockerfile               # the image Cloud Run runs
├── .github/workflows/       # CI (tests + Docker smoke test) and deploy to Cloud Run
├── tests/                   # pytest -- covers several real bugs found during development
├── docs/
│   ├── retrain-for-forces.md     # Part 2: diagnosis, plan, every result
│   ├── force-baseline.md         # Part 2: the scalar drag baseline and what it means for the GNN
│   ├── drag-field-model.md       # Part 2: the wall-shear output for friction drag, and its pilot
│   └── model_cards/              # Hub model-card notes, one per published export
├── initial_investigation.ipynb   # first dataset exploration
├── fno_investigation.ipynb       # diagnosing the FNO's training-objective mismatch
├── comparison.ipynb              # FNO vs GNN: training curves, timing, accuracy, qualitative plots
├── run_testset.ipynb             # final numbers on the true held-out test set
├── colab_train_forces.ipynb      # Part 2: 3-seed training on a Colab GPU
└── data/
    ├── split.json                # train/val split
    ├── results/                  # evaluation outputs (tracked)
    │   ├── original/             #   Part 1: FNO and GNN, val and test
    │   └── forces/               #   Part 2: baseline, ablations, long runs, 3-seed test set
    ├── Dataset/                  # AirfRANS (gitignored)
    ├── cache/                    # grid caches, weight maps, normaliser (gitignored)
    ├── checkpoints/              # model weights + training histories (gitignored)
    └── serving_artifacts*/       # export_serving.py output (gitignored)
```
