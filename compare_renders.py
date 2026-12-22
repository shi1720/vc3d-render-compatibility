"""Compare original published intensity stacks with crops rendered from their registered meshes."""
import json
from pathlib import Path
import sys

import numpy as np
import zarr

ROOT = Path(__file__).resolve().parent


def metrics(reference, rendered):
    if reference.shape != rendered.shape or reference.dtype != rendered.dtype:
        raise ValueError(f"Expected {reference.shape}/{reference.dtype}, got {rendered.shape}/{rendered.dtype}")
    covered = (reference != 0) | (rendered != 0)
    count = np.count_nonzero(covered)
    if count == 0:
        raise ValueError("Neither stack contains a rendered surface")
    delta = np.abs(reference.astype(np.int16) - rendered)
    plane_pixels = covered.sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        plane_error = delta.sum(axis=(1, 2)) / plane_pixels
    return {
        "voxels": int(count),
        "exact_fraction": float(np.count_nonzero((delta == 0) & covered) / count),
        "mean_absolute_error": float(delta.sum() / count),
        "max_absolute_error": int(delta.max()),
        "reference_nonzero": int(np.count_nonzero(reference)),
        "new_nonzero": int(np.count_nonzero(rendered)),
        "worst_plane_mae": float(np.nanmax(plane_error)),
    }


if __name__ == "__main__":
    case = sys.argv[1]
    reference = np.load(ROOT / f"{case}-reference.npy", allow_pickle=False)
    results = {}
    for path in sys.argv[2:]:
        p = Path(path)
        stack = zarr.open_group(p, mode="r", use_consolidated=False)["0"]
        result = metrics(reference, np.asarray(stack[:]))
        results[p.name] = result
        print(p.name, json.dumps(result), flush=True)
    (ROOT / f"{case}-comparison.json").write_text(json.dumps(results, indent=2) + "\n")
