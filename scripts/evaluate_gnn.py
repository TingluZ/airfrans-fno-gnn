"""
Evaluate one GNN checkpoint, or a seed ensemble, on val or test simulations

    python scripts/evaluate_gnn.py                                  # default k-NN checkpoint, val
    python scripts/evaluate_gnn.py --split test --checkpoint checkpoints/A.pt
    python scripts/evaluate_gnn.py --split test --checkpoint A.pt B.pt C.pt --out forces/results_ens.json

Reports, per target channel, the relative L2 over all points and the surface
RMSE / training std (as before), and now also lift and drag: Cl and Cd
integrated from the predicted fields with AirfRANS's own force code
(afrans.forces), compared with the same integral of the CFD solution.

With several checkpoints, the ensemble prediction is the mean of the
members' fields, and the Cl spread across members is checked as a trust
signal: does a large spread go with a large error?
"""

import argparse
import json

import airfrans as af
import numpy as np
import torch

from afrans.config import CACHE_DIR, CKPT_DIR, DATA_ROOT, RESULTS_DIR, TARGET_NAMES, TrainConfig
from afrans.engine import resolve_device
from afrans.forces import force_coefficients, force_summary, spread_vs_error, wall_slip
from afrans.graph_dataset import build_graph
from afrans.metrics import relative_l2, summarize
from afrans.models.gnn import build_gnn
from afrans.normalise import Normaliser
from afrans.splits import load_split, simulation_names


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**ck["train_cfg"])
    model = build_gnn(cfg)
    model.load_state_dict(ck["model"])
    print(f"{path} (epoch {ck.get('epoch', '?')}, val_loss {ck.get('val_loss', float('nan')):.5f})")
    return model.to(device).eval(), cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph", choices=["knn", "mesh"], default="knn",
                   help="picks the default checkpoint and the results filename")
    p.add_argument("--checkpoint", nargs="+", help="one or more; several = seed ensemble")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--limit", type=int, help="check only the first N sims, e.g. 20")
    p.add_argument("--no-forces", action="store_true", help="skip Cl/Cd (saves ~1 s per sim)")
    p.add_argument("--out", help="results json; a relative path is under data/results/, "
                   "e.g. forces/x.json (default original/results_gnn[_mesh][_test].json)")
    p.add_argument("--device", default="cpu",
                   help="cpu (default), cuda, mps or auto. Not taken from the checkpoint: "
                        "a model trained on Colab records cuda, which a Mac doesn't have")
    args = p.parse_args()
    if args.checkpoint is None:
        args.checkpoint = [str(CKPT_DIR / (TrainConfig(model="gnn", graph=args.graph).run_name() + ".pt"))]

    device = resolve_device(TrainConfig(model="gnn", device=args.device))
    members = [load(c, device) for c in args.checkpoint]
    cfg = members[0][1]
    for _, c in members[1:]:
        if (c.graph, c.k_neighbors) != (cfg.graph, cfg.k_neighbors):
            raise SystemExit("ensemble members must share one graph type and k")

    norm = Normaliser()
    norm.load(CACHE_DIR / "normaliser.npz")

    if args.split == "val":
        names = load_split(names=simulation_names("full"))["val_names"]
    else:
        names = simulation_names("full", train=False)
    if args.limit:
        names = names[:args.limit]
    print(f"evaluating on {len(names)} {args.split} simulations, graph={cfg.graph}, "
          f"{len(members)} member(s)...")

    all_errs, surf_errs, force_rows, cl_members = [], [], [], []
    for i, name in enumerate(names):
        data = build_graph(name, norm, k=cfg.k_neighbors, graph=cfg.graph).to(device)
        with torch.no_grad():
            preds = [norm.inverse_target(
                         m(data.x, data.edge_index, surface=data.surface).cpu().numpy())
                     for m, _ in members]
        pred = np.mean(preds, axis=0)
        true = norm.inverse_target(data.y.cpu().numpy())
        surf = data.surface.cpu().numpy()

        all_errs.append(relative_l2(pred, true))
        surf_errs.append(relative_l2(pred, true, mask=surf,
                                     ref_norm=norm.target_std * np.sqrt(surf.sum())))

        if not args.no_forces:
            sim = af.Simulation(root=str(DATA_ROOT), name=name)
            if len(members) > 1:
                cl_members.append([force_coefficients(sim, y)[0]["cl"] for y in preds])
            f_pred, f_true = force_coefficients(sim, pred)
            row = {"name": name, **f_pred, **{f"{k}_true": v for k, v in f_true.items()},
                   "wall_slip": wall_slip(pred, surf, float(sim.inlet_velocity))}
            force_rows.append(row)

        if (i + 1) % 20 == 0:
            print(f"    {i + 1}/{len(names)}")

    results = {
        "checkpoints": args.checkpoint,
        "split": args.split,
        "n_sims": len(names),
        "all_points": summarize(all_errs, TARGET_NAMES),
        "surface_points": summarize(surf_errs, TARGET_NAMES),
    }

    print(f"\n{'target':10s} {'all pts (mean±std)':22s} {'surface (rel. to global std)':22s}")
    for t in TARGET_NAMES:
        a, s = results["all_points"][t], results["surface_points"][t]
        print(f"{t:10s} {a['mean']:6.1%} ± {a['std']:5.1%}       {s['mean']:6.1%} ± {s['std']:5.1%}")

    if force_rows:
        fs = force_summary(force_rows)
        fs["wall_slip_mean"] = float(np.mean([r["wall_slip"] for r in force_rows]))
        results["forces"] = fs
        results["forces_per_sim"] = force_rows
        print(f"\nCl MAE {fs['cl_mae']:.3f} (Spearman {fs['cl_spearman']:.3f})   "
              f"Cd MAE {fs['cd_mae']:.4f} vs mean CFD Cd {fs['cd_mean_true']:.4f} "
              f"(Spearman {fs['cd_spearman']:.3f})")
        print(f"negative Cd: {fs['cd_negative']}/{fs['n_sims']}   "
              f"wall speed / U: {fs['wall_slip_mean']:.3f} (CFD: 0)")
        print("mean Cd split, predicted vs CFD: pressure "
              f"{np.mean([r['cd_p'] for r in force_rows]):.4f} vs "
              f"{np.mean([r['cd_p_true'] for r in force_rows]):.4f}, viscous "
              f"{np.mean([r['cd_v'] for r in force_rows]):.4f} vs "
              f"{np.mean([r['cd_v_true'] for r in force_rows]):.4f}")
        if cl_members:
            sv = spread_vs_error(cl_members, [r["cl_true"] for r in force_rows])
            results["ensemble"] = sv
            print(f"ensemble Cl spread: mean {sv['cl_spread_mean']:.3f}, max {sv['cl_spread_max']:.3f}; "
                  f"Spearman(spread, |error|) {sv['spread_error_spearman']:.2f} "
                  "(> 0 means spread flags bad cases)")

    if args.out:
        out_path = RESULTS_DIR / args.out   # an absolute --out stays absolute
    else:
        suffix = ("" if cfg.graph == "knn" else f"_{cfg.graph}") + ("" if args.split == "val" else "_test")
        out_path = RESULTS_DIR / "original" / f"results_gnn{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
