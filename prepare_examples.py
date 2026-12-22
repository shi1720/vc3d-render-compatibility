"""Retrieve public mesh and reference crops, then write a calibration configuration."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from subprocess import run

import numpy as np

SERVER = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SCROLL = "PHerc0139"
EXAMPLES = (
    ("w035-a", "20260317000000-w035_2026031718",
     "20260317000000-on-20250728140407-9.362um.tifxyz",
     "9.362um-1.2m-113keV-volume-20250728140407.zarr",
     "20250728140407-9.362um-1.2m-113keV-masked.zarr", 9.362, 28, (2816, 2560, 64, 64)),
    ("w035-b", "20260317000000-w035_2026031718",
     "20260317000000-on-20250728140407-9.362um.tifxyz",
     "9.362um-1.2m-113keV-volume-20250728140407.zarr",
     "20250728140407-9.362um-1.2m-113keV-masked.zarr", 9.362, 28, (1952, 2208, 64, 64)),
    ("w050", "20260302000001-w050_2026030220",
     "20260302000001-on-20260102150214-2.399um.tifxyz",
     "2.399um-0.22m-78keV-volume-20260102150214.zarr",
     "20260102150214-2.399um-0.2m-78keV-masked.zarr", 2.399, 109, (7200, 9728, 32, 32)),
)


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return
    partial = target.with_name(target.name + ".download")
    run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
         "--max-time", "120", "--output", str(partial), url], check=True)
    partial.replace(target)


def prepare(example, output):
    case, segment, mesh_name, surface, source, voxel_um, depth, crop = example
    segment_url = f"{SERVER}/{SCROLL}/segments/{segment}"
    mesh = output / mesh_name
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetch(f"{segment_url}/mesh/{mesh_name}/{name}", mesh / name)
    surface_url = f"{segment_url}/surface-volumes/{surface}/0"
    metadata_path = output / surface / ".zarray"
    fetch(f"{surface_url}/.zarray", metadata_path)
    model = json.loads(metadata_path.read_text())
    if model["chunks"] != [depth, 128, 128] or model["dtype"] != "|u1" or model["compressor"] is not None:
        raise ValueError("Unexpected published stack chunk format")
    x, y, width, height = crop
    reference = np.zeros((depth, height, width), dtype=np.uint8)

    def read_chunk(tile):
        row, col = tile
        key = f"0/{row}/{col}"
        chunk = output / surface / key
        fetch(f"{surface_url}/{key}", chunk)
        pixels = np.fromfile(chunk, dtype=np.uint8).reshape(depth, 128, 128)
        xa, xb = max(x, col * 128), min(x + width, (col + 1) * 128)
        ya, yb = max(y, row * 128), min(y + height, (row + 1) * 128)
        return xa, xb, ya, yb, pixels[:, ya - row * 128:yb - row * 128, xa - col * 128:xb - col * 128]

    tiles = [(row, col) for row in range(y // 128, (y + height - 1) // 128 + 1)
             for col in range(x // 128, (x + width - 1) // 128 + 1)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for xa, xb, ya, yb, pixels in pool.map(read_chunk, tiles):
            reference[:, ya - y:yb - y, xa - x:xb - x] = pixels
    reference_path = output / f"{case}-reference.npy"
    np.save(reference_path, reference, allow_pickle=False)
    return {
        "id": case, "reference": str(reference_path), "mesh": str(mesh),
        "volume": f"s3://vesuvius-challenge-open-data/{SCROLL}/volumes/{source}/",
        "crop": list(crop), "pixels_per_voxel": 1, "level": 0, "slices": depth,
        "voxel_um": voxel_um, "slice_step": 1, "flip_normals": True,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("example-data"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = [prepare(example, output) for example in EXAMPLES]
    renderers = [
        {"name": "archived-linear", "interpolation": "linear", "executable": str(args.legacy.resolve(strict=True))},
        *[{"name": f"current-{mode}", "interpolation": mode, "executable": str(args.current.resolve(strict=True))}
          for mode in ("linear", "bicubic")],
    ]
    (output / "calibration-input.json").write_text(json.dumps({"cases": cases, "renderers": renderers}, indent=2) + "\n")
    (output / "new-render-recipe.json").write_text(json.dumps(cases[0], indent=2) + "\n")


if __name__ == "__main__":
    main()
