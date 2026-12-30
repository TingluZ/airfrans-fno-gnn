"""
Package the trained k-NN GNN and a spread of test airfoils for the API

Run on the machine that holds the checkpoint, normaliser and AirfRANS dataset:

    python scripts/export_serving.py --out data/serving_artifacts
    python scripts/export_serving.py --out data/serving_artifacts --upload tingluzhang/airfrans-gnn

--upload pushes the folder to a Hugging Face model repo using the local Hub
login (`hf auth login`), creating the repo if needed. --revision puts it on a
branch of that repo instead of main, for a model that consumers cannot run
yet (aero-lab-agent reads main), e.g. --revision forces-v2.

Several --checkpoint paths export a seed ensemble: the first becomes model.pt
(what the API serves), and all of them go to members/ with members.json. The
deploy workflow bakes the folder into the Cloud Run image. Case ids match the
portfolio explorer's (position in the test set).

For each exported case the model is also run through the serving path
(float32 arrays, afrans.inference), and the relative L2 error is printed next
to the evaluation path's as a check that the two agree before uploading.
"""

import argparse
import json
import time
from pathlib import Path

import airfrans as af
import numpy as np
import torch

from afrans.config import CACHE_DIR, CKPT_DIR, DATA_ROOT, TrainConfig
from afrans.graph_dataset import (
    PRESSURE,
    build_graph,
    freestream_scale,
    inflow_speed,
    panel_inputs,
    speed_factors,
)
from afrans.panel import order_polyline
from afrans.inference import load_gnn, predict_case
from afrans.metrics import relative_l2
from afrans.serving import save_case, save_model
from afrans.splits import simulation_names
from afrans.web_export import ATTRIBUTION


def model_card(model, cfg, n_cases, n_members):
    """Hugging Face model card (the repo's README.md) for this export.

    The architecture numbers come from the exported checkpoint, so the card
    always describes the model it ships with."""
    n_params = sum(q.numel() for q in model.parameters()) / 1e3
    context = (f", plus a pooled airfoil-shape context of width {2 * cfg.global_context}"
               if cfg.global_context else "")
    members = (f"a {n_members}-seed ensemble under `members/` (listed in `members.json`), "
               if n_members else "")
    a = ATTRIBUTION
    return f"""---
license: odbl
tags: [graph-neural-network, cfd, airfrans, surrogate-model]
---

# AirfRANS GraphSAGE surrogate (serving artifacts)

A {cfg.n_layers}-layer GraphSAGE network (PyTorch Geometric `SAGEConv`, {cfg.hidden_channels} hidden channels,
~{n_params:.0f}k parameters{context}) on an 8-nearest-neighbour graph, predicting velocity,
kinematic pressure and turbulent viscosity around 2D airfoils. Run: `{cfg.run_name()}`.
Code, training and evaluation: https://github.com/TingluZ/airfrans-fno-gnn

Contents: `model.pt` (weights + config), `normaliser.npz`, {members}and {n_cases} test airfoils
from AirfRANS under `cases/` (mesh positions, wall distance, normals, surface
mask and the CFD solution), listed in `cases.json`.

## Data notice

The cases are a derivative of the AirfRANS dataset (Bonnet et al., NeurIPS 2022
Datasets and Benchmarks Track, {a["paper_url"]}), licensed under the Open Database
License (ODbL) v1.0, and shared under the same licence. Source: {a["data_url"]}
"""


def pick_cases(names, n):
    """n test cases spread evenly over angle of attack (AirfRANS names carry
    u_inf and the angle in degrees as their 3rd and 4th fields)"""
    aoa = np.array([float(name.split("_")[3]) for name in names])
    order = np.argsort(aoa)
    return sorted(order[np.linspace(0, len(order) - 1, n).round().astype(int)].tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--n-cases", type=int, default=20)
    p.add_argument("--checkpoint", nargs="+",
                   default=[str(CKPT_DIR / (TrainConfig(model="gnn").run_name() + ".pt"))],
                   help="one checkpoint, or several for a seed ensemble (first = model.pt)")
    p.add_argument("--upload", metavar="REPO_ID", help="Hugging Face model repo, e.g. tingluzhang/airfrans-gnn")
    p.add_argument("--revision", help="branch of the Hub repo to upload to (default: main)")
    p.add_argument("--card-note", metavar="FILE",
                   help="Markdown file added to the model card as a 'Performance' section, "
                        "e.g. the test-set numbers and caveats of this export")
    args = p.parse_args()

    out = Path(args.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)

    model, cfg, norm = load_gnn(args.checkpoint[0], CACHE_DIR / "normaliser.npz")
    save_model(out / "model.pt", model, cfg)
    norm.save(out / "normaliser.npz")

    members = []
    if len(args.checkpoint) > 1:
        (out / "members").mkdir(exist_ok=True)
        for j, path in enumerate(args.checkpoint):
            m, c, _ = load_gnn(path, CACHE_DIR / "normaliser.npz")
            save_model(out / "members" / f"{j}.pt", m, c)
            members.append({"file": f"members/{j}.pt", "run_name": c.run_name(), "seed": c.seed})
        (out / "members.json").write_text(json.dumps(members, indent=2))

    names = simulation_names("full", train=False)
    cases, t0 = [], time.time()
    for i in pick_cases(names, args.n_cases):
        s = af.Simulation(root=str(DATA_ROOT), name=names[i])
        pos, sdf, normals = s.position, s.sdf, s.normals
        aoa, u_inf = float(s.angle_of_attack), float(s.inlet_velocity)
        truth = np.concatenate([s.velocity, s.pressure, s.nu_t], axis=-1)
        outline = None
        if cfg.panel_pressure:   # the serving path needs the outline to run the panel method
            segments = np.asarray(s.airfoil.lines).reshape(-1, 3)[:, 1:]
            outline = s.airfoil_position[order_polyline(s.airfoil_position, segments)]
        save_case(out / "cases" / f"{i}.npz", pos, sdf, normals, s.surface, truth, outline=outline)

        # evaluation path, exactly as evaluate_gnn.py runs it
        data = build_graph(names[i], norm, k=cfg.k_neighbors, panel=cfg.panel_pressure)
        if cfg.panel_pressure:
            data = panel_inputs(data, norm)
        if cfg.freestream_units:
            data = freestream_scale(data, norm)
        with torch.no_grad():
            y_eval = norm.inverse_target(model(data.x, data.edge_index, surface=data.surface).numpy())
        if cfg.freestream_units:
            y_eval = y_eval / speed_factors(inflow_speed(data.x, norm))
        if cfg.panel_pressure:
            y_eval[:, PRESSURE] += data.p_inv.numpy()[:, 0]

        # serve-path check: the arrays exactly as the API will load them
        y_serve = predict_case(model, cfg, norm, pos.astype(np.float32), sdf.astype(np.float32),
                               normals.astype(np.float32), aoa, u_inf, surface=s.surface,
                               outline=outline)
        e_eval, e_serve = relative_l2(y_eval, truth), relative_l2(y_serve, truth)
        print(f"  case {i:3d}  aoa {np.degrees(aoa):6.2f}  rel L2 eval {np.round(e_eval, 4)}  "
              f"serve {np.round(e_serve, 4)}  ({time.time() - t0:.0f}s)")

        cases.append({"id": i, "name": names[i], "aoa_deg": round(float(np.degrees(aoa)), 3),
                      "u_inf": round(u_inf, 3), "n_points": int(len(pos)), "file": f"cases/{i}.npz"})

    (out / "cases.json").write_text(json.dumps(cases, indent=2))
    (out / "README.md").write_text(model_card(model, cfg, len(cases), len(members)))
    if args.card_note:
        card = (out / "README.md").read_text()
        note = Path(args.card_note).read_text().strip()
        head, sep, rest = card.partition("\n## Data notice")
        (out / "README.md").write_text(f"{head.rstrip()}\n\n## Performance\n\n{note}\n\n{sep.lstrip()}{rest}")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\nwrote {len(cases)} cases, {size / 1e6:.0f} MB, to {out}")

    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.upload, repo_type="model", exist_ok=True)
        if args.revision:
            api.create_branch(args.upload, repo_type="model", branch=args.revision, exist_ok=True)
        api.upload_folder(repo_id=args.upload, repo_type="model", folder_path=str(out),
                          revision=args.revision, commit_message=f"Export serving artifacts ({cfg.run_name()})")
        where = f"/tree/{args.revision}" if args.revision else ""
        print(f"uploaded to https://huggingface.co/{args.upload}{where}")


if __name__ == "__main__":
    main()
