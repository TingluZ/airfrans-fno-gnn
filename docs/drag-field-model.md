# Drag from the field: the wall-shear output

Step 2 of the drag plan. The goal is a GNN whose fields and forces agree: the drag you get by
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

Cost: about 7 h on the Mac CPU (no credits), or under 1 h on a Colab T4.

Compare with `results_gnn_h32_l4_k8_gc16_lr0.001_s42_sw1_long300.json` (same 40 val sims, no
shear output): Cd_v MAE 0.0051, 2 of 40 negative Cd_v, Cd MAE 0.023, Cl MAE 0.097.

| outcome on the 40 val sims | meaning | next |
|---|---|---|
| Cd_v MAE < 0.0005 and no negative Cd_v, Cl MAE ≤ 0.11 | the shear is learned better than a constant | step 3 (pressure), then a 3-seed run |
| Cd_v MAE 0.0005 to 0.002 | learned, but not yet better than a constant | try `--hidden-channels 64` or weight 3 before step 3 |
| Cd_v MAE > 0.002, or Cl clearly worse | the shear output is not helping at this size | stop; rethink before spending GPU time |

Pressure drag is untouched by this step, so total Cd will still be off: that is step 3.

## Not done yet

- aero-lab-agent: its NumPy port would need the 2 extra output channels and
  `viscous_coefficients`'s integration, once a shear model is published.
- The Colab notebook still trains without the shear output; add the flag after the pilot.
