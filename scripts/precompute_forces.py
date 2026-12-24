"""
CFD force coefficients for every simulation, cached once

    python scripts/precompute_forces.py                  # full_train + full_test, ~6 min on a Mac
    python scripts/precompute_forces.py --task full --limit 20

Writes data/results/forces/cfd_coefficients.json:

    {"source": ..., "sims": {name: {"split": "train"|"test", "cd": ..., "cd_p": ...,
                                    "cd_v": ..., "cl": ..., "cl_p": ..., "cl_v": ...}}}

These are AirfRANS's own integrals of the stored CFD solution
(`Simulation.force_coefficient(reference=True)`), the same numbers the GNN
evaluation scores against as *_true. The scalar baseline (force_baseline.py)
trains on them, and later steps reuse them (e.g. a Cd loss needs Cd per sim).

Reading a simulation loads its ~180k-point mesh, so this takes ~0.4 s per sim;
the file is small (~1000 x 6 numbers) and tracked in git like the other results.
An existing file is extended, not recomputed: sims already in it are skipped.
"""

import argparse
import json
from pathlib import Path

import airfrans as af

from afrans.config import DATA_ROOT, RESULTS_DIR
from afrans.forces import FORCE_KEYS, _flatten
from afrans.splits import simulation_names

OUT = RESULTS_DIR / "forces" / "cfd_coefficients.json"


def cfd_coefficients(name, root=DATA_ROOT):
    """{cd, cd_p, cd_v, cl, cl_p, cl_v} of the stored CFD solution of one simulation."""
    sim = af.Simulation(root=str(root), name=name)
    return _flatten(sim.force_coefficient(reference=True))


def load(path=OUT):
    """{name: {split, cd, ...}}; empty if the file does not exist yet."""
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text())["sims"]


def save(sims, path=OUT):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "source": "airfrans Simulation.force_coefficient(reference=True)",
        "keys": list(FORCE_KEYS),
        "n_sims": len(sims),
        "sims": dict(sorted(sims.items())),
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(body, indent=1))
    tmp.replace(path)   # atomic: an interrupted run never leaves half a file
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="full", help="AirfRANS task whose train/test lists are used")
    p.add_argument("--root", default=str(DATA_ROOT))
    p.add_argument("--limit", type=int, help="only the first N sims of each split (a quick check)")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    sims = load(args.out)
    todo = []
    for split, train in (("train", True), ("test", False)):
        names = simulation_names(args.task, train=train, manifest=Path(args.root) / "manifest.json")
        todo += [(n, split) for n in names[: args.limit] if n not in sims]
    print(f"{len(sims)} cached, {len(todo)} to compute")

    for i, (name, split) in enumerate(todo, 1):
        sims[name] = {"split": split, **cfd_coefficients(name, args.root)}
        if i % 50 == 0 or i == len(todo):
            save(sims, args.out)   # checkpoint as we go
            print(f"  {i}/{len(todo)}")
    print(f"wrote {save(sims, args.out)} ({len(sims)} sims)")


if __name__ == "__main__":
    main()
