"""
The FNO's error floor: what the point -> grid -> point round trip alone costs

Passes the true CFD fields (not a model) through the same interpolation the FNO uses:
raw values onto the regular grid (cells outside the mesh hull = 0, as in the training
cache), then back to the mesh points. Whatever error remains, no FNO on that grid can
go below it.

Scored with the same metrics as evaluate.py and evaluate_gnn.py (relative L2 over all
points, surface RMSE / training std, surface Cp RMSE, optionally Cl and Cd), so the floor
can be set directly beside the model errors.

    python scripts/grid_floor.py                          # test split, 3 resolutions
    python scripts/grid_floor.py --limit 20 --no-forces   # quick look
    python scripts/grid_floor.py --res 256 128            # one resolution (NX NY)
"""

import argparse
import json

import airfrans as af
import numpy as np
from evaluate import sim_array
from scipy.spatial import Delaunay

from afrans.config import (
    CACHE_DIR,
    DATA_ROOT,
    POS,
    RESULTS_DIR,
    SURFACE,
    TARGET_NAMES,
    TARGETS,
    GridConfig,
)
from afrans.forces import force_coefficients, force_summary
from afrans.interpolate import grid_to_point, point_to_grid
from afrans.metrics import relative_l2, summarize
from afrans.normalise import Normaliser
from afrans.splits import load_split, simulation_names

PRESSURE = 2
DEFAULT_RES = [(128, 64), (256, 128), (512, 256)]


def round_trip(values, tri, pos, grid_cfg, outside="clamp"):
    """(N, C) values at the mesh points -> grid -> back to the same points"""
    gx, gy = grid_cfg.mesh()
    grid = point_to_grid(values, tri, gx, gy, fill_value=0.0)
    return grid_to_point(grid, pos, grid_cfg, outside=outside)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--res", type=int, nargs=2, action="append", metavar=("NX", "NY"),
                   help="grid resolution; repeat for several (default 128x64, 256x128, 512x256)")
    p.add_argument("--limit", type=int, help="only the first N sims")
    p.add_argument("--no-forces", action="store_true", help="skip Cl/Cd of the round-tripped fields")
    p.add_argument("--out", default="original/grid_floor.json", help="relative to data/results/")
    args = p.parse_args()
    resolutions = [tuple(r) for r in args.res] if args.res else DEFAULT_RES

    norm = Normaliser()
    norm.load(CACHE_DIR / "normaliser.npz")

    if args.split == "test":
        names = simulation_names("full", train=False)
    else:
        names = load_split(names=simulation_names("full"))[f"{args.split}_names"]
    if args.limit:
        names = names[:args.limit]
    # keyed NX x NY, as in the README (GridConfig.tag is H x W)
    cfgs = {f"{nx}x{ny}": GridConfig(grid_res_x=nx, grid_res_y=ny) for nx, ny in resolutions}
    print(f"round trip of the CFD fields on {len(names)} {args.split} simulations, grids {', '.join(cfgs)}")

    rows = {tag: {"all": [], "surf": [], "cp": [], "forces": []} for tag in cfgs}
    for i, name in enumerate(names):
        s = af.Simulation(root=str(DATA_ROOT), name=name)
        sim = sim_array(s)
        pos, y_true = sim[:, POS], sim[:, TARGETS]
        surf = sim[:, SURFACE] > 0.5
        u_inf = float(s.inlet_velocity)
        tri = Delaunay(pos)
        for tag, cfg in cfgs.items():
            y = round_trip(y_true, tri, pos, cfg)
            r = rows[tag]
            r["all"].append(relative_l2(y, y_true))
            r["surf"].append(relative_l2(y, y_true, mask=surf, ref_norm=norm.target_std * np.sqrt(surf.sum())))
            r["cp"].append(float(np.sqrt(np.mean((y[surf, PRESSURE] - y_true[surf, PRESSURE]) ** 2))
                                 / (0.5 * u_inf ** 2)))
            if not args.no_forces:
                f, f_true = force_coefficients(s, y)
                r["forces"].append({"name": name, **f, **{f"{k}_true": v for k, v in f_true.items()}})
        if (i + 1) % 20 == 0:
            print(f"    {i + 1}/{len(names)}")

    results = {"split": args.split, "n_sims": len(names), "outside": "clamp",
               "grid_keys": "NX x NY (points along x, then y)", "grids": {}}
    for tag, r in rows.items():
        entry = {
            "all_points": summarize(r["all"], TARGET_NAMES),
            "surface_points": summarize(r["surf"], TARGET_NAMES),
            "surface_cp_rmse_mean": float(np.mean(r["cp"])),
            "surface_cp_rmse_median": float(np.median(r["cp"])),
        }
        if r["forces"]:
            entry["forces"] = force_summary(r["forces"])
        results["grids"][tag] = entry

    print(f"\n{'grid':9s}" + "".join(f"{t + ' all':>15s}" for t in TARGET_NAMES)
          + "".join(f"{t + ' surf':>15s}" for t in TARGET_NAMES) + f"{'Cp RMSE':>9s}")
    for tag, e in results["grids"].items():
        print(f"{tag:9s}" + "".join(f"{e['all_points'][t]['mean']:15.1%}" for t in TARGET_NAMES)
              + "".join(f"{e['surface_points'][t]['mean']:15.1%}" for t in TARGET_NAMES)
              + f"{e['surface_cp_rmse_median']:9.3f}")
        if "forces" in e:
            f = e["forces"]
            print(f"{'':9s}Cl MAE {f['cl_mae']:.4f}   Cd MAE {f['cd_mae']:.5f}   negative Cd {f['cd_negative']}")

    out_path = RESULTS_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
