"""
Train the GraphSAGE surrogate

    python scripts/train_gnn.py --limit 20 --epochs 2                 # smoke test
    python scripts/train_gnn.py                                       # the published baseline
    python scripts/train_gnn.py --surface-weight 1 --global-context 16 --seed 1 --device cuda \
        --graph-cache /content/graphs                                 # force-aware run on Colab

See docs/retrain-for-forces.md for the plan and what each flag is for.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from afrans.config import CACHE_DIR, TrainConfig
from afrans.engine import DragTerm, fit_gnn, resolve_device
from afrans.graph_dataset import AirfRANSGraphDataset, surface_feature_stats
from afrans.models.gnn import SHAPE_COLS, build_gnn
from afrans.normalise import Normaliser
from afrans.splits import load_split, simulation_names

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="use only the first N train/val sims, e.g. 20")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--hidden-channels", type=int)
    p.add_argument("--n-layers", type=int)
    p.add_argument("--graph", choices=["knn", "mesh"],
                   help="knn (default): k nearest neighbours; mesh: the real CFD mesh connectivity")
    p.add_argument("--k", type=int, help="k in the k-NN graph (ignored for --graph mesh)")
    p.add_argument("--num-workers", type=int,
                   help="worker processes to prefetch/build graphs in parallel with training")
    p.add_argument("--seed", type=int)
    p.add_argument("--no-slip-weight", type=float)
    p.add_argument("--surface-weight", type=float,
                   help="loss = MSE(all points) + w * MSE(surface points); try 1")
    p.add_argument("--global-context", type=int,
                   help="width of the pooled airfoil-shape vector given to every node; try 16")
    p.add_argument("--wall-shear-weight", type=float,
                   help="> 0 adds a wall-shear output, loss + w * MSE(shear on the surface); try 1. "
                        "Friction drag then comes from it (docs/drag-field-model.md)")
    p.add_argument("--panel-pressure", action="store_true",
                   help="give every node the potential-flow Cp of a panel method and learn the pressure "
                        "as a correction to it (docs/drag-field-model.md); ~15 s per sim once, cached")
    p.add_argument("--freestream-units", action="store_true",
                   help="rescale every case's targets to the same inflow speed (velocity by U, pressure "
                        "by U^2) so slow and fast cases weigh the same in the loss")
    p.add_argument("--cd-weight", type=float,
                   help="> 0 adds w * ((Cd_pred - Cd_CFD) / 0.01)^2 per sim to the loss; needs "
                        "--wall-shear-weight (friction drag comes from the shear output); try 1")
    p.add_argument("--cl-weight", type=float,
                   help="> 0 adds w * ((Cl_pred - Cl_CFD) / 0.1)^2 per sim to the loss; needs "
                        "--wall-shear-weight. With --cd-weight it pins the whole surface force")
    p.add_argument("--cd-start", type=int,
                   help="first epoch with the Cd/Cl terms (default 10: the fields learn first)")
    p.add_argument("--resume", action="store_true",
                   help="continue from <run>.last.pt if a cut-off run left one (saved every epoch)")
    p.add_argument("--device", default="cpu",
                   help="cpu (default, as the published runs), cuda on Colab, or auto")
    p.add_argument("--graph-cache", metavar="DIR",
                   help="save built graphs here and reuse them from epoch 2 on (~16 GB)")
    p.add_argument("--tag", help="checkpoint filename suffix, e.g. 'ns_sweep_1'. "
                   "Defaults to 'smoke' whenever --limit is used, so a throwaway "
                   "run can never silently collide with a real checkpoint's filename.")
    args = p.parse_args()

    tag = args.tag if args.tag is not None else ("smoke" if args.limit else "")

    overrides = {
        "epochs":args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "hidden_channels":args.hidden_channels,
        "n_layers": args.n_layers,
        "k_neighbors": args.k,
        "graph": args.graph,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "no_slip_weight": args.no_slip_weight,
        "surface_weight": args.surface_weight,
        "global_context": args.global_context,
        "wall_shear_weight": args.wall_shear_weight,
        "cd_weight": args.cd_weight,
        "cl_weight": args.cl_weight,
        "cd_start": args.cd_start,
    }

    train_cfg = TrainConfig(**{k: v for k, v in overrides.items() if v is not None},
                            model="gnn", device=args.device, tag=tag, panel_pressure=args.panel_pressure,
                            freestream_units=args.freestream_units)
    torch.manual_seed(train_cfg.seed)
    if (train_cfg.cd_weight or train_cfg.cl_weight) and not train_cfg.wall_shear_weight:
        p.error("--cd-weight/--cl-weight need --wall-shear-weight: friction comes from the shear output")

    norm =Normaliser()
    norm.load(CACHE_DIR / "normaliser.npz")

    split = load_split(names = simulation_names("full"))
    train_names, val_names = split["train_names"], split["val_names"]
    if args.limit:
        train_names = train_names[:args.limit]
        val_names = val_names[:max(1, args.limit // 9)]

    cache = None
    if args.graph_cache:
        g = f"knn{train_cfg.k_neighbors}" if train_cfg.graph == "knn" else train_cfg.graph
        cache = Path(args.graph_cache) / g   # graphs don't depend on the model, only on these
    extras = {"wall_shear": train_cfg.wall_shear_weight > 0, "panel": train_cfg.panel_pressure,
              "freestream": train_cfg.freestream_units, "drag": train_cfg.cd_weight > 0,
              "lift": train_cfg.cl_weight > 0}
    train_ds = AirfRANSGraphDataset(train_names, norm, k=train_cfg.k_neighbors,
                                    graph=train_cfg.graph, cache_dir=cache, **extras)
    val_ds = AirfRANSGraphDataset(val_names, norm, k=train_cfg.k_neighbors,
                                  graph=train_cfg.graph, cache_dir=cache, **extras)
    print(f"train {len(train_ds)} sims, val {len(val_ds)} sims, graph={train_cfg.graph}")

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True, num_workers = train_cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size = train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    model = build_gnn(train_cfg)
    if model.encoder is not None:
        mean, std = surface_feature_stats(train_names, norm)
        model.encoder.set_input_stats(mean[SHAPE_COLS], std[SHAPE_COLS])
        print(f"surface encoder input std (x, y, nx, ny): {np.round(std[SHAPE_COLS], 3)}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{train_cfg.run_name()} device={resolve_device(train_cfg)} {n_params / 1e6:.1f}M params")

    drag = (DragTerm(norm, panel=train_cfg.panel_pressure, freestream=train_cfg.freestream_units)
            if train_cfg.cd_weight else None)
    lift = (DragTerm(norm, panel=train_cfg.panel_pressure, freestream=train_cfg.freestream_units,
                     lift=True) if train_cfg.cl_weight else None)
    history, ckpt_path = fit_gnn(model, train_loader, val_loader, train_cfg, drag=drag, lift=lift,
                                 resume=args.resume)

    history_path = ckpt_path.with_suffix(".json")
    history_path.write_text(json.dumps(history, indent=2))
    print(f"best checkpoint: {ckpt_path}")
    print(f"history:    {history_path}")


if __name__ == "__main__":
    main()
