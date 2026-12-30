# Drag from the field: the wall-shear output

Step 2 of the drag work. The goal is a GNN whose fields and forces agree: the drag obtained by
integrating its predicted surface quantities should match the CFD. The bar is the scalar
baseline from step 1 ([force-baseline.md](force-baseline.md)): test Cd MAE 0.0006.

## Why friction drag was wrong

Drag has two parts of similar size (test-set means): pressure Cd_p 0.0056 and friction
Cd_v 0.0070. Friction is the integral of the wall shear stress, and without a shear output
it comes from the velocity gradient at the wall: the predicted velocity of the first points off
the wall (about 2e-6 chord away) divided by that distance. The CFD velocity there is tiny and
the wall velocity is zero, so a small error in the predicted near-wall velocity becomes a large
shear error, of either sign. The forces-v2 ensemble's Cd_v MAE is 0.0078, larger than Cd_v
itself, and the seeds give negative Cd_v in 121, 19 and 84 of 200 test cases. Cd_v barely
varies across the dataset (std 0.0006), so predicting its mean everywhere would score 0.00047.

## What changed

- **Target** (`graph_dataset.wall_shear_target`). AirfRANS's own wall shear,
  `Simulation.wallshearstress(reference=True)`: the CFD velocity Jacobian on the mesh, times
  the molecular viscosity, projected on the wall normal. This is what `force_coefficient`
  integrates for Cd_v, so a perfect prediction gives exactly the CFD friction drag. Stored as
  (tau_x, tau_y) / (0.5 U^2) / `CF_SCALE`, the local skin-friction vector in units of 0.01,
  so it is O(1) like the normalised fields. Both components, not the magnitude: about 10% of
  surface points have shear against the flow, around stagnation and in separated regions.
- **Model** (`models/gnn.py`, `wall_shear=True`). The last SAGEConv gets 2 more output
  channels. Shear at a wall node is set by the velocity of its neighbours just off the wall,
  which is what that layer aggregates, so no separate head is needed. The forward pass still
  returns only the 4 fields unless called with `return_shear=True`, so inference, serving and
  export are unchanged.
- **Loss** (`engine.gnn_loss`). `+ wall_shear_weight * MSE(shear, target)` over surface nodes
  only. Validation includes the same term, so checkpoints are picked on it too.
- **Data** (`AirfRANSGraphDataset(wall_shear=True)`). Computing the shear costs about 0.4 s per
  sim, once: it is stored in the graph cache. A graph cached without it is rebuilt once.
- **Forces** (`forces.viscous_coefficients`). Integrates a given shear the way AirfRANS does
  (onto the airfoil polyline, point to segment averages, times segment length, rotated into the
  inflow frame). `evaluate_gnn.py` uses it whenever the model has the shear output: `cd_v` and
  `cl_v` come from the output, the old gradient values stay as `cd_v_field` and `cl_v_field`,
  and the shear itself is scored as `cf_mae`.
- **Flag**. `train_gnn.py --wall-shear-weight 1`; the run name gains `_ws1`.

## Tests

- `test_cfd_shear_reproduces_the_dataset_viscous_drag`: the CFD shear, scaled to the training
  target and back, integrates to the dataset's Cd_v to 1e-5 relative (two real sims; skipped
  when no raw data is available, set `AFRANS_TEST_DATA` to a folder with a few sims).
- `test_viscous_coefficients_of_uniform_shear`: constant shear on a square outline integrates
  to shear times perimeter, at 0° and 90° inflow.
- `test_shear_output_is_extra_and_off_by_default`, `test_wall_shear_loss_counts_surface_nodes_only`,
  `test_shear_head_trains`, `test_wall_shear_rebuilds_a_cache_entry_made_without_it`.
- A CPU smoke run on 2 real sims (3 epochs) went through training, checkpointing and the
  force evaluation with the shear output.

## Pilot: run before any 3-seed training

Same settings as the 22 December 300-sim run, so the only change is the shear output:

```bash
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --tag long300 --graph-cache data/graph_cache
python scripts/evaluate_gnn.py --limit 40 \
    --checkpoint data/checkpoints/gnn_h32_l4_k8_gc16_lr0.001_s42_sw1_ws1_long300.pt \
    --out forces/results_gnn_h32_l4_k8_gc16_lr0.001_s42_sw1_ws1_long300.json
```

Cost: about 7 h on a local CPU (no Colab credits), or under 1 h on a Colab T4.

Compare with `results_gnn_h32_l4_k8_gc16_lr0.001_s42_sw1_long300.json` (same 40 val sims, no
shear output): Cd_v MAE 0.0051, 2 of 40 negative Cd_v, Cd MAE 0.023, Cl MAE 0.097.

| outcome on the 40 val sims | meaning | next |
|---|---|---|
| Cd_v MAE < 0.0005 and no negative Cd_v, Cl MAE ≤ 0.11 | the shear is learned better than a constant | step 3 (pressure), then a 3-seed run |
| Cd_v MAE 0.0005 to 0.002 | learned, but not yet better than a constant | try `--hidden-channels 64` or weight 3 before step 3 |
| Cd_v MAE > 0.002, or Cl clearly worse | the shear output is not helping at this size | stop; rethink before spending GPU time |

Pressure drag is untouched by this step, so total Cd will still be off: that is step 3.

## Pilot result (25 December 2026)

Local CPU run, seed 42, 300 train sims, 50 epochs, the same 40 val sims as the run without the
shear output. Reference points on these 40 sims: predicting the training mean of Cd_v scores
0.00055 (the table's 0.0005 was the test-set figure), and the step 1 quadratic model 0.00019.

| | Cd_v MAE | negative Cd_v | Cl MAE | Cd MAE | surface pressure | pressure, all points | wall speed / U |
|---|---:|---:|---:|---:|---:|---:|---:|
| without shear output | 0.0051 | 2/40 | 0.097 | 0.023 | 18.1% | 57.5% | 0.035 |
| with shear output (`ws1`) | 0.00060 | 0/40 | 0.209 | 0.030 | 21.3% | 70.8% | 0.063 |

Mean Cd split with the shear output, predicted vs CFD: pressure 0.0163 vs 0.0068, viscous
0.0067 vs 0.0069. Friction from the velocity gradient on the same model: Cd_v MAE 0.0215.

- **Friction drag is fixed in kind.** Error down 8x, no sign flips, the mean right. But
  0.00060 is no better than predicting the mean (0.00055): the output has the level of Cd_v
  but not yet its variation between cases.
- **The fields paid for it.** Every field got worse (surface nu_t 3.3% to 6.8%, vx 5.7% to
  10.0%), Cl MAE doubled and pressure drag now overshoots. With 32 hidden channels the four
  shared layers have to serve the shear too.
- **Verdict:** the "Cl clearly worse" row of the table: no 3-seed run on this setting.

### Next: two local runs in parallel

One isolates the loss weight, one the capacity:

```bash
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 0.1 --tag long300 --graph-cache data/graph_cache
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --hidden-channels 64 --tag long300 --graph-cache data/graph_cache
```

Evaluate each with `evaluate_gnn.py --limit 40` as above (run names `..._sw1_ws0.1_long300`
and `gnn_h64_..._sw1_ws1_long300`). Keep a setting if Cl MAE is back to about 0.10 and
Cd_v MAE is below 0.00055 with no negative Cd_v.

## Not done yet

- aero-lab-agent: its NumPy port would need the 2 extra output channels and
  `viscous_coefficients`'s integration, once a shear model is published.
- The Colab notebook still trains without the shear output; add the flag after the pilot.

### Follow-up runs (25 December 2026)

Same 40 val sims. "No shear output" is the 22 December run; A and B are the two runs above.

| | Cd_v MAE | neg. Cd_v | Cl MAE | Cd MAE | Cd_p mean (CFD 0.0068) | surface vx / vy / p / nu_t | pressure, all points |
|---|---:|---:|---:|---:|---:|---|---:|
| no shear output (h32) | 0.0051 | 2/40 | 0.097 | 0.023 | +0.0010 | 5.7 / 6.1 / 18.1 / 3.3% | 57.5% |
| shear, weight 1 (h32) | 0.00060 | 0/40 | 0.209 | 0.030 | +0.0163 | 10.0 / 9.9 / 21.3 / 6.8% | 70.8% |
| A: shear, weight 0.1 (h32) | 0.00106 | 0/40 | 0.134 | 0.021 | +0.0117 | 8.3 / 8.0 / 19.6 / 5.0% | 66.0% |
| B: shear, weight 1, h64 | 0.00077 | 0/40 | **0.078** | 0.019 | −0.0058 | 5.9 / 6.4 / 17.7 / 4.7% | 58.1% |

Predicting the mean Cd_v scores 0.00055 on these sims; the step 1 quadratic model 0.00019.

- **Capacity, not the loss weight, was the problem.** A lower weight (A) left the fields
  worse and the shear worse too. Doubling the channels (B) brings the fields back to the run
  without shear (nu_t on the surface still a little worse) and gives the best Cl of any 300-sim
  run.
- **The shear output keeps friction drag right in sign and level** in every run (0/40
  negative, mean within 0.0008), where the velocity gradient of the same models is off by
  0.005 to 0.02. It does not yet beat a constant on case-to-case variation; Cd_v varies little
  (std 0.0006), so that is a hard bar, and the full 800-sim run is the next chance to clear it.
- **Pressure drag is now the error that matters.** In B it undershoots (mean −0.0058 against
  +0.0068) and 14 of 40 cases have negative total Cd. That is step 3.

**Setting carried forward:** `--hidden-channels 64 --wall-shear-weight 1`.

## Step 3: pressure as a correction to a panel method

**Why.** Pressure drag is the integral of p times the x-component of the wall normal; the front
and back of the airfoil nearly cancel, so a 2% pressure error can flip its sign. In run B it
undershoots (mean −0.0058 against +0.0068). Potential flow gets most of the surface pressure
right and integrates to zero drag by construction (d'Alembert), so the GNN now learns only what
viscosity changes.

**What changed**

- `src/afrans/panel.py` (new): a Hess-Smith panel method (constant-strength sources on every
  panel, one shared vortex strength, Kutta condition at the sharp trailing edge), with the
  potential-flow Cp anywhere in the field. `order_polyline` turns AirfRANS's unordered outline
  segments into the clockwise order the method needs; the module docstring walks through the
  equations.
- `graph_dataset.inviscid_cp`: potential-flow Cp at every mesh point, about 15 to 20 s per sim
  (1e3 panels x 1.8e5 points), cached with the graphs like the wall shear.
- `graph_dataset.panel_inputs`, `--panel-pressure`: every node gets the potential-flow Cp as an
  8th input, and the pressure target becomes p − p_inv in the same normalised units. The run
  name gains `_pp`.
- `evaluate_gnn.py` and `inference.predict_case(outline=...)` add p_inv back, so every reported
  number is about the full pressure.

**Checked**

- Potential-flow physics (`tests/test_panel.py`): zero lift for a symmetric airfoil at 0°;
  |Cd| < 1e-3 at −4° to 14°, halving with twice the panels; lift slope 2π(1 + 0.77 t) within
  3%; NACA 2412 Cl(0°) = 0.256; far field matches a point vortex of circulation Cl/2.
- On two AirfRANS cases: inviscid Cl 8% and 15% above the CFD pressure lift (0.808 vs 0.750,
  1.405 vs 1.222), as expected without a boundary layer. Within 0.001 chord of the wall, the
  potential-flow pressure is off the CFD by an RMS of 0.20 and 0.41 in Cp, against a signal of
  1.6; beyond 0.1 chord, by 0.01 and 0.03.
- A 3-epoch CPU smoke run on 2 real sims with `--panel-pressure --wall-shear-weight 1
  --hidden-channels 64` went through caching, training, checkpointing and `evaluate_gnn.py`.

**Pilot** (local CPU, run B's settings plus the panel pressure):

```bash
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --hidden-channels 64 --panel-pressure --tag long300 \
    --graph-cache data/graph_cache
python scripts/evaluate_gnn.py --limit 40 \
    --checkpoint data/checkpoints/gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_long300.pt \
    --out forces/results_gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_long300.json
```

The first epoch adds the panel solution to each cached graph (about 1.5 h for 333 sims, once);
after that an epoch costs the same as run B. The evaluation runs the panel method too (~20 s
per sim, ~13 min for 40).

| on the 40 val sims, against run B | next |
|---|---|
| Cd_p mean within ±0.002 of the CFD (0.0068), Cd MAE < 0.010, negative Cd ≤ 2/40, Cl MAE ≤ 0.09 | full-data 3-seed run (Colab) |
| pressure drag better but Cd MAE ≥ 0.010 | look at which cases fail (likely high angle, separated) before step 4 |
| pressure drag no better, or Cl clearly worse | stop: the correction is not easier to learn than the pressure |

### Panel-pressure pilot result (26 December 2026)

Local CPU run, `--hidden-channels 64 --wall-shear-weight 1 --panel-pressure`, same 40 val sims
(`results_gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_long300.json`):

| | Cd_v MAE | Cl MAE | Cd MAE | negative Cd | Cd_p mean (CFD 0.0068) | pressure, all points / surface |
|---|---:|---:|---:|---:|---:|---:|
| run B (no panel) | 0.00077 | 0.078 | 0.019 | 14/40 | −0.0058 | 58.1% / 17.7% |
| panel pressure | **0.00042** | 0.085 | 0.011 | 7/40 | −0.0031 | **24.7% / 8.8%** |

The pressure field error more than halved, and friction drag now beats predicting the mean
(0.00055). Total drag still fails the bar, and the errors are not spread evenly. Split by
inflow speed:

| inflow | sims | Cd MAE | negative Cd | Cl MAE | Cd_p bias |
|---|---:|---:|---:|---:|---:|
| below 45 m/s | 8 | 0.029 | 6 | 0.181 | −0.029 |
| 45 m/s and above | 32 | 0.0064 | 1 | 0.061 | −0.005 |

Run B has the same pattern (Cd MAE 0.048 below 45 m/s). The pressure-drag error correlates
with 1/U² (0.65). The cause is the target scaling, not the physics: kinematic pressure grows
with U², and one global normaliser for all cases means a 35 m/s case's pressures are ~6x smaller
than an 85 m/s case's, so it weighs (35/85)⁴ ≈ 3% as much in the squared error. Its Cd, which
divides by its own 0.5 U², then shows that neglected error ~6x enlarged. 22% of training cases
are below 45 m/s, so they are not rare, only down-weighted.

## Freestream units

`--freestream-units` rescales every case's targets to what they would be at the reference
inflow `U_REF` = 60 m/s (velocity and nu_t x U_REF/U, pressure x (U_REF/U)²) before the usual
normaliser (`graph_dataset.freestream_scale`). Two cases with the same Cp field then have the
same pressure target whatever their speed. Evaluation and inference divide by the same factors
to get physical units back; the shear output was already in skin-friction units. The run name
gains `_fu`. Tested: a slow and a fast case with the same flow shape get identical targets, the
round trip is exact, and a 3-epoch CPU smoke run with all flags went through training and
`evaluate_gnn.py`.

**Pilot** (the panel-pressure run plus `--freestream-units`; the graph cache already holds the
panel solution, so no extra first-epoch cost):

```bash
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --hidden-channels 64 --panel-pressure --freestream-units \
    --tag long300 --graph-cache data/graph_cache
python scripts/evaluate_gnn.py --limit 40 \
    --checkpoint data/checkpoints/gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_fu_long300.pt \
    --out forces/results_gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_fu_long300.json
```

| on the 40 val sims | next |
|---|---|
| Cd MAE below 45 m/s close to the faster cases (≤ 0.010), overall Cd MAE < 0.010, negative Cd ≤ 2/40, Cl MAE ≤ 0.09, faster cases no worse | full-data 3-seed run (Colab) |
| slow cases better but a bias in Cd_p remains at all speeds (−0.005 above 45 m/s now) | step 4, the Cd loss, aimed at that bias |
| slow cases no better | the cause is physical (lower Re, more separation), not the scaling: weight them or add data |

### Freestream-units pilot result (26 December 2026)

Same 40 validation sims; results in
`data/results/forces/results_gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_fu_long300.json`.

| run | Cl MAE | Cd MAE | negative Cd | Cd_v MAE | Cd_p mean, predicted vs CFD |
|---|---:|---:|---:|---:|---:|
| panel pressure | 0.085 | 0.0109 | 7/40 | 0.00042 | — |
| + freestream units | **0.042** | **0.0061** | **1/40** | **0.00033** | 0.0093 vs 0.0068 |

The speed problem is gone: Cd MAE 0.0059 below 45 m/s and 0.0062 above. Cd ranking is fair
(Spearman 0.74). What is left is a bias in pressure drag, +0.0025 on average, that grows with
thickness (correlation 0.57) and angle (+0.0066 at 10–16°); the worst cases are 16–20% thick at
9–11°, about +0.011 too high. One outlier is a separated case (5% thick, −4.4°, CFD Cd 0.046,
predicted ~0). This matches the second row of the table above: step 4 next, on the local CPU.

## Step 4: the Cd loss

The fields can be right on average and still integrate to the wrong drag, because drag is a
small difference of large pressure forces on the front and back of the airfoil; the field loss
weighs every node's error equally, whatever its share of drag. `--cd-weight w` adds, per sim,

    w * ((Cd_pred - Cd_CFD) / 0.01)^2

so the model is also told the one number that the field must integrate to.

**Drag as a weighted sum.** AirfRANS's `force_coefficient` is linear in the surface pressure
and shear, so it can be written as per-node weights: Cd = Σ w_p·p + w_v·(τ·d), with d the
inflow direction (`forces.drag_weights`). A segment takes the mean of its two end points; a
point gets half of each neighbouring segment's length (times its normal, for pressure), over
0.5 U². One detail matters: AirfRANS's segment normal is the *mean of its two point normals*
(it rebuilds cell data from point data), not the segment's own normal; using the latter is 4%
off in Cd_p. With that, the weights give AirfRANS's Cd_p and Cd_v to 1e-7 on real sims
(`tests/test_forces.py`). The weights are cached in the graph (`cd_w`), so the first epoch adds
them to the existing cache cheaply (no extra solver work).

**In the loss** (`engine.DragTerm`): the pressure output is turned back into kinematic pressure
exactly as evaluation does (undo the normaliser, undo the freestream rescaling, add the
potential-flow pressure), the shear output into kinematic shear, and both are summed per graph
with the weights. Every step is linear, so each surface node's pressure and shear get a gradient
in proportion to its share of drag; nodes off the surface get none from this term. The CFD Cd
goes through the same sum from the targets, so there is no integration mismatch. Needs the
wall-shear output (friction drag comes from it).

**Start epoch.** The term starts at epoch `--cd-start` (default 10): on an untrained model the
drag error is large and noisy, and its gradient would fight the fields before they exist. The
validation loss changes meaning when it starts, so the best checkpoint is chosen again from
that epoch on. The run name gains `_cd{w}`.

**Tested:** weights reproduce the dataset drag; the whole chain (graph with every extra →
panel inputs → freestream scaling → `DragTerm`) gives the CFD Cd from the targets; Cd is summed
per graph within a batch; only surface pressure (and shear) get a gradient; the flag refuses to
run without the shear output. 3-epoch CPU smoke run on 2 sims through training and
`evaluate_gnn.py`.

**Pilot** (the freestream-units run plus the Cd loss; same cost, ~7 h on a local CPU):

```bash
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --hidden-channels 64 --panel-pressure --freestream-units \
    --cd-weight 1 --tag long300 --graph-cache data/graph_cache
python scripts/evaluate_gnn.py --limit 40 \
    --checkpoint data/checkpoints/gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_fu_cd1_long300.pt \
    --out forces/results_gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_fu_cd1_long300.json
```

| on the 40 val sims | next |
|---|---|
| Cd_p bias within ±0.002, Cd MAE < 0.0061, Cl MAE and field errors no more than ~5% worse | full-data 3-seed run with the Cd loss (Colab) |
| Cd better but the fields or Cl clearly worse | try `--cd-weight 0.3` |
| Cd no better | drop the loss; the freestream-units model goes to the 3-seed run as it is |

### Cd-loss pilot result (27 December 2026)

Same 40 validation sims; results in
`data/results/forces/results_gnn_h64_l4_k8_gc16_lr0.001_s42_sw1_ws1_pp_fu_cd1_long300.json`.

| run | Cl MAE (bias) | Cd MAE (bias) | Cd Spearman | Cd_v MAE | surface p | all-point nu_t |
|---|---:|---:|---:|---:|---:|---:|
| freestream units | **0.042** (−0.016) | 0.0061 (+0.0024) | 0.74 | **0.00033** | **7.7%** | **39%** |
| + `--cd-weight 1` | 0.077 (+0.034) | **0.0016** (−0.0013) | **0.93** | 0.00080 | 12.3% | 56% |

Drag passes both bars (36/40 cases within 0.002, no negative Cd), but the third bar fails. Case by
case, the Cl error grew on exactly the cases whose drag had been too high, thick sections (15–20%)
at 9–14°: from about right to +0.14 to +0.30. The correlation of the change in Cl error with the
true Cl is 0.59. The loss fixes one component of the pressure force, and the model satisfied it
by turning that force rather than correcting it; at angle, turning it to cut drag adds lift.
Separately, every field got worse, even nu_t, which drag never sees, so the term is also too
strong for a model of this size. The separated outlier is still missed by 0.035 (12 loss units
squared).

### Lift term and two parallel pilots

`--cl-weight w` adds `w * ((Cl_pred - Cl_CFD) / 0.1)^2` with the same machinery (`cl_w` lift
weights, `DragTerm(lift=True)`; matches AirfRANS's Cl exactly; the cache gains `cl_w` in ~1 s a
sim). With both, the loss constrains the whole surface force, not one component. Run name gains
`_cl{w}`.

Two runs at once on a local CPU, same as runs A and B (each ~7 h; ~10 h side by side):

```bash
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --hidden-channels 64 --panel-pressure --freestream-units \
    --cd-weight 0.3 --tag long300 --graph-cache data/graph_cache
python scripts/train_gnn.py --limit 300 --epochs 50 --surface-weight 1 --global-context 16 \
    --wall-shear-weight 1 --hidden-channels 64 --panel-pressure --freestream-units \
    --cd-weight 0.3 --cl-weight 0.3 --tag long300 --graph-cache data/graph_cache
```

Only the second needs the lift weights; it adds them to each cached graph during its first
epoch, and the write is atomic, so the two runs can share the cache. Evaluate each with `--limit 40` as before
(checkpoints `..._pp_fu_cd0.3_long300` and `..._pp_fu_cd0.3_cl0.3_long300`).

| on the 40 val sims | next |
|---|---|
| a run with Cd MAE ≤ 0.003, Cl MAE ≤ 0.045, surface p ≤ 8.5% | that run's settings go to the 3-seed full run (Colab) |
| only the Cl term helps Cl | keep both terms; tune their weights |
| neither keeps Cl and fields | the freestream-units model goes forward as it is, with the scalar baseline for Cd |

### Lower-weight pilots (27–28 December 2026)

Same 40 validation sims. Surface Cp RMSE is the speed-independent surface error added to
`evaluate_gnn.py` on 27 December (the "surface pressure" column is in kinematic pressure, so it
grows with U²).

| run | Cl MAE | Cd MAE | Cd Spearman | surface p | surface Cp RMSE, median | all-point vy / nu_t |
|---|---:|---:|---:|---:|---:|---:|
| freestream units | 0.042 | 0.0061 | 0.74 | **7.7%** | **0.059** | 33% / 39% |
| `--cd-weight 1` | 0.077 | **0.0016** | **0.93** | 12.3% | — | 44% / 56% |
| `--cd-weight 0.3` | 0.063 | **0.0016** | 0.89 | 11.0% | — | 42% / 50% |
| `--cd-weight 0.3 --cl-weight 0.3` | **0.010** | 0.0022 | 0.83 | 10.1% | 0.074 | 42% / 45% |
| `--cd-weight 0.1 --cl-weight 0.1` | 0.011 | 0.0021 | 0.79 | 9.2% | 0.071 | **33% / 39%** |

- **The lift term works.** Constraining both force components took Cl MAE from 0.063 to 0.010:
  with drag alone, the model turned the pressure force instead of correcting it.
- **At 0.1 the fields recover**, except surface pressure. Velocity and nu_t errors are within 1%
  of the freestream run, and the all-point pressure error is lower (median 0.114 against 0.139).
- **Surface Cp is worse at high angle.** The median surface Cp RMSE misses the bar set before the
  run (≤ 0.062). The extra error is in 27 of 40 cases and tracks the angle of attack (correlation
  0.65), not speed or thickness; the six worst are at 11–14°, and their Cl is better, not worse.
  Likely, the model gets the force right but smooths the tall, narrow leading-edge suction peak
  that RMSE weighs most (not checked against the fields).
- **One case all models miss:** `airFoil2D_SST_50.077_-4.416_2.834_4.029_1.0_5.156` (5% thick,
  −4.4°, separated, CFD Cd 0.046), surface Cp RMSE ~2.9 in every run. The panel method gives a
  leading-edge suction peak of Cp −11.6 there, where the separated flow never goes below −1; its
  panel Cp error (RMSE 3.1) is the model's error. Thin leading edges at off-design angles will do
  the same. A trust-gate check on strong panel suction peaks would catch them without retraining.
- Cd from the model (0.0021) is still worse than the scalar baseline on the same sims (0.00146).

**Decision (28 December):** take the `--cd-weight 0.1 --cl-weight 0.1` model to the 3-seed
full run, accepting the surface Cp miss at high angle for the lift and drag gains. Notebook:
[colab_train_forces_v3.ipynb](../colab_train_forces_v3.ipynb). Its first epoch builds every graph
with the panel method (~15–20 s a sim on CPU), so seed 42 starts slowly; seeds 43 and 44 read the
cache.

**Resuming (28 December).** Colab sessions without Pro+ stop at 12 h, and the first seed takes
~9 h (6 h of it building the 800 graphs, ~27 s each on Colab's CPU). `train_gnn.py --resume`
continues a cut-off run: every epoch saves the run's state to `<run>.last.pt` beside the best
checkpoint (model, optimiser, history, best val loss, RNG), and the settings must match except
device, workers and epoch count, so a Colab run can be finished locally. Seed 44 is cheapest to train
locally: a new Colab session would download the data and rebuild every graph again (~9 h, ~16
CU), while the local machine already has ~340 of the graphs cached and costs nothing (~2.5 h to build the
rest, then ~20 min an epoch, ~20 h in all; it can be split over nights with `--resume`).

## forces-v3: full training, test set (29 December 2026)

Cd 0.1 + Cl 0.1 model, all 720 training sims, 50 epochs, seeds 42, 43, 44 (42 and 43 on a Colab
T4, best epochs 46–49). Evaluated on the 200 test sims on a local CPU. Results:
`data/results/forces/results_gnn_forces_v3_test_{s42,ensemble}.json`.

| | Cl MAE (max) | Cd MAE (max) | Cd Spearman | negative Cd | pressure error, all / surface |
|---|---:|---:|---:|---:|---:|
| forces-v2 ensemble (23 Dec) | 0.086 (0.67) | 0.018 (0.074) | −0.21 | 82 | 34% / 11.4% |
| quadratic regression on the name | 0.033 | 0.00063 | 0.969 | 0 | — |
| gradient boosting on the name | 0.035 | **0.00059** | 0.957 | 0 | — |
| forces-v3 seed 42 | 0.010 | 0.0012 | 0.947 | 0 | 9.5% / 5.7% |
| **forces-v3 ensemble** | **0.0075** (0.14) | 0.00075 (0.004) | **0.985** | 0 | **7.4% / 5.4%** |

- **Lift is solved for this dataset:** 11x better than forces-v2 and 4x better than the best
  regression on the name.
- **Drag is now as good as the regressions:** Cd MAE 0.00075 against 0.00059–0.00063, and the
  ranking is better (Spearman 0.985 against 0.957–0.969). Friction drag: Cd_v MAE 0.00017, none
  negative.
- **The fields got better, not worse, than forces-v2:** the surface-pressure trade-off accepted in
  the pilot was against the freestream-units model, not against what is published. Per-case
  surface Cp RMSE was not saved for forces-v2, so the comparison uses the older metric.
- **Surface Cp still worsens at high angle:** median Cp RMSE 0.047 / 0.042 / 0.066 / 0.117 for
  angles −6–0 / 0–5 / 5–10 / 10–16° (Spearman 0.60 with |angle|; none with thickness or speed).
  The worst six are all 12–15°, mostly thin (5.7–9%): the leading-edge suction peak. The largest
  surface errors in the older metric (U 86–90) are the same high-angle cases, inflated by that
  metric's U² scaling (Spearman 0.66 with U).
- **Pressure drag is slightly too high, systematically:** +0.00067 on average (5% of Cd), positive
  in 166 of 200 cases, larger at low speed (Spearman −0.44 with U) and at high angle (+0.0009 at
  10–16°). Small next to the Cd error, but a candidate for a calibration if Cd is shown to users.
- **The seed spread is a weak trust signal now:** Spearman 0.27 with the Cl error (forces-v2:
  0.41), mean spread 0.015, max 0.055. With a worst Cl error of 0.14 there is little left to flag;
  aero-lab-agent's gate threshold (0.2 spread) would never fire and needs recalibrating.

**Export.** `export_serving.py` now handles panel-pressure and freestream-units models: case files
carry the airfoil outline (the serve path runs the panel method on it), and the eval and serve
paths agree exactly on a smoke checkpoint. To publish to the Hub's `forces-v3` branch:

```bash
python scripts/export_serving.py --out data/serving_v3 \
    --checkpoint data/checkpoints/gnn_h64_l4_k8_gc16_lr0.001_s4{4,2,3}_sw1_ws1_pp_fu_cd0.1_cl0.1.pt \
    --upload tingluzhang/airfrans-gnn --revision forces-v3
```

(seed 44 first: it becomes `model.pt`, the best single seed by val loss.)
