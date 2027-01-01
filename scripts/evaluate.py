"""
Point-space evaluation of a trained FNO checkpoint on train, val or test simulations

Reads simulations directly with af.Simulation rather than the grid cache:
the cache holds no point data (see cache.py), and a simulation takes ~0.2 s to read.

    python scripts/evaluate.py                          # val, default density-weighted checkpoint
    python scripts/evaluate.py --split test             # -> data/results/original/results_fno_test.json
    python scripts/evaluate.py --checkpoint data/checkpoints/fno_..._64x128.pt --suffix _smoke

Reports the same numbers as evaluate_gnn.py, so the two models can be set side by side:
per target channel, the relative L2 over all points and the surface RMSE / training std;
the surface Cp RMSE (pressure error in units of 0.5 U^2, so a slow and a fast case count
the same); and Cl and Cd integrated from the predicted fields with AirfRANS's own force code.

About 0.8% of mesh points lie outside the FNO's grid box. They get the value at the
nearest box edge (--outside clamp, the default). The all-points error is also reported
with linear extrapolation there (all_points_extrapolated), which is how the originally
published FNO numbers were computed. Surface points are all inside the box, so the
surface numbers don't depend on this.
"""

import argparse
import json

import airfrans as af
import numpy as np
import torch
from scipy.spatial import Delaunay

from afrans.config import (
    CACHE_DIR,
    CKPT_DIR,
    DATA_ROOT,
    FEATURES,
    POS,
    RESULTS_DIR,
    SURFACE,
    TARGET_NAMES,
    TARGETS,
    GridConfig,
    TrainConfig,
)
from afrans.engine import resolve_device
from afrans.forces import force_coefficients, force_summary, wall_slip
from afrans.interpolate import features_to_grid, grid_to_point
from afrans.metrics import relative_l2, summarize
from afrans.models.fno import build_fno
from afrans.normalise import Normaliser
from afrans.splits import load_split, simulation_names

PRESSURE = 2   # pressure's column in the targets


def load_full_sim(name):
    """
    Reassemble AirfRANS's own 12-column layout from a new Simulation --
    must match af.dataset.load's column order exactly
    """
    return sim_array(af.Simulation(root=str(DATA_ROOT), name=name))


def sim_array(s):
    """af.Simulation -> (N, 12) array in AirfRANS's column order"""
    inlet = (np.array([np.cos(s.angle_of_attack), np.sin(s.angle_of_attack)])
             * s.inlet_velocity).reshape(1, 2) * np.ones_like(s.sdf) #signed distance field
    return np.concatenate([s.position,
                           inlet,
                           s.sdf,
                           s.normals,
                           s.velocity,
                           s.pressure,
                           s.nu_t,
                           s.surface.reshape(-1, 1)],
                           axis=-1)


def predict_grid(model, normaliser, grid_cfg, device, sim):
    """
    One simulation, point cloud -> grid -> model -> normalised (4, H, W) grid.
    The input grid is built the way the training cache builds it (features_to_grid).
    """
    tri = Delaunay(sim[:, POS])
    x_grid = features_to_grid(sim[:, FEATURES], tri, normaliser, grid_cfg)
    x = torch.from_numpy(x_grid).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(x)[0].cpu().numpy()


def predict_sim(model, normaliser, grid_cfg, device, sim, outside="clamp"):
    """
    One simulation, point cloud -> grid -> model -> point cloud, physical units
    """
    y_grid = predict_grid(model, normaliser, grid_cfg, device, sim)
    return normaliser.inverse_target(grid_to_point(y_grid, sim[:, POS], grid_cfg, outside=outside))


def in_box(pos, grid_cfg):
    return ((pos[:, 0] >= grid_cfg.x_min) & (pos[:, 0] <= grid_cfg.x_max)
            & (pos[:, 1] >= grid_cfg.y_min) & (pos[:, 1] <= grid_cfg.y_max))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # train.py always trains with the density-weighted loss
    default_ckpt = CKPT_DIR / (TrainConfig(loss_weighting="density").run_name(GridConfig()) + ".pt")
    p.add_argument("--checkpoint", default=str(default_ckpt))
    p.add_argument("--suffix", default="", help="normaliser suffix, e.g. _smoke")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--limit", type=int, help="check only the first N sims, e.g. 20")
    p.add_argument("--outside", choices=["clamp", "extrapolate"], default="clamp",
                   help="value for mesh points outside the grid box (see above)")
    p.add_argument("--no-forces", action="store_true", help="skip Cl/Cd (saves ~1 s per sim)")
    p.add_argument("--out", help="results json; a relative path is under data/results/ "
                   "(default original/results.json for val, original/results_fno_<split>.json otherwise)")
    args = p.parse_args()

    # weights_only=False: this checkpoint carries plain-dict config alongside
    # tensors, and it's a file this project wrote itself, not a download
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    train_cfg = TrainConfig(**ck["train_cfg"])
    grid_cfg = GridConfig(**ck["grid_cfg"])
    device = resolve_device(train_cfg)

    model = build_fno(train_cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()

    norm = Normaliser()
    norm.load(CACHE_DIR / f"normaliser{args.suffix}.npz")

    if args.split == "test":
        names = simulation_names("full", train=False)
    else:
        names = load_split(names=simulation_names("full"))[f"{args.split}_names"]
    if args.limit:
        names = names[:args.limit]
    print(f"{args.checkpoint} (epoch {ck['epoch']}, val_loss {ck['val_loss']:.5f})")
    print(f"evaluating on {len(names)} {args.split} simulations, grid {grid_cfg.tag}...")

    other = "extrapolate" if args.outside == "clamp" else "clamp"
    all_errs, all_errs_other, surf_errs, force_rows, outside_frac = [], [], [], [], []
    for i, name in enumerate(names):
        s = af.Simulation(root=str(DATA_ROOT), name=name)
        sim = sim_array(s)
        pos = sim[:, POS]
        y_true = sim[:, TARGETS]
        surf = sim[:, SURFACE] > 0.5
        inside = in_box(pos, grid_cfg)
        outside_frac.append(float(1 - inside.mean()))

        y_grid = predict_grid(model, norm, grid_cfg, device, sim)
        y_pred = norm.inverse_target(grid_to_point(y_grid, pos, grid_cfg, outside=args.outside))
        y_other = norm.inverse_target(grid_to_point(y_grid, pos, grid_cfg, outside=other))

        all_errs.append(relative_l2(y_pred, y_true))
        all_errs_other.append(relative_l2(y_other, y_true))
        surf_errs.append(relative_l2(
            y_pred, y_true, mask=surf,
            ref_norm=norm.target_std * np.sqrt(surf.sum())
            ))

        if not args.no_forces:
            u_inf = float(s.inlet_velocity)
            f_pred, f_true = force_coefficients(s, y_pred)
            force_rows.append({
                "name": name, **f_pred, **{f"{k}_true": v for k, v in f_true.items()},
                "wall_slip": wall_slip(y_pred, surf, u_inf),
                "u_inf": u_inf,
                "outside_box": outside_frac[-1],
                "surface_outside_box": int((surf & ~inside).sum()),
                "all_err": [float(e) for e in all_errs[-1]],
                "surface_err": [float(e) for e in surf_errs[-1]],
                # surface pressure error in Cp: the same for a slow and a fast case
                "surface_cp_rmse": float(np.sqrt(np.mean(
                    (y_pred[surf, PRESSURE] - y_true[surf, PRESSURE]) ** 2)) / (0.5 * u_inf ** 2)),
            })

        if (i+1) % 20 == 0:
            print(f"    {i + 1}/{len(names)}")

    results = {
        "checkpoints": [args.checkpoint],
        "normaliser": f"normaliser{args.suffix}.npz",
        "split": args.split,
        "n_sims": len(names),
        "outside": args.outside,
        "outside_box_fraction_mean": float(np.mean(outside_frac)),
        "all_points": summarize(all_errs, TARGET_NAMES),
        f"all_points_{other}": summarize(all_errs_other, TARGET_NAMES),
        "surface_points": summarize(surf_errs, TARGET_NAMES),
    }

    print(f"\n{'target':10s} {'all pts (mean±std)':22s} {'surface (rel. to global std)':22s}")
    for t in TARGET_NAMES:
        a, sp = results["all_points"][t], results["surface_points"][t]
        print(f"{t:10s} {a['mean']:6.1%} ± {a['std']:5.1%}       "
              f"{sp['mean']:6.1%} ± {sp['std']:5.1%}")
    print(f"mesh points outside the grid box: {np.mean(outside_frac):.2%} on average; all-points error "
          f"with {other} there: " + ", ".join(f"{t} {results[f'all_points_{other}'][t]['mean']:.1%}"
                                              for t in TARGET_NAMES))

    if force_rows:
        fs = force_summary(force_rows)
        fs["wall_slip_mean"] = float(np.mean([r["wall_slip"] for r in force_rows]))
        cp_err = np.array([r["surface_cp_rmse"] for r in force_rows])
        fs["surface_cp_rmse_mean"], fs["surface_cp_rmse_median"] = float(cp_err.mean()), float(np.median(cp_err))
        fs["surface_points_outside_box"] = int(sum(r["surface_outside_box"] for r in force_rows))
        results["forces"] = fs
        results["forces_per_sim"] = force_rows
        print(f"\nCl MAE {fs['cl_mae']:.3f} (Spearman {fs['cl_spearman']:.3f})   "
              f"Cd MAE {fs['cd_mae']:.4f} vs mean CFD Cd {fs['cd_mean_true']:.4f} "
              f"(Spearman {fs['cd_spearman']:.3f})")
        print(f"negative Cd: {fs['cd_negative']}/{fs['n_sims']}   "
              f"wall speed / U: {fs['wall_slip_mean']:.3f} (CFD: 0)")
        print(f"surface Cp RMSE: mean {cp_err.mean():.4f}, median {np.median(cp_err):.4f}; "
              f"surface points outside the grid box: {fs['surface_points_outside_box']}")

    if args.out:
        out_path = RESULTS_DIR / args.out   # an absolute --out stays absolute
    else:
        out_path = RESULTS_DIR / "original" / ("results.json" if args.split == "val"
                                               else f"results_fno_{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
