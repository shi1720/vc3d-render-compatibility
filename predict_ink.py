"""Run a released 9 µm ink checkpoint on a calibrated VC3D render."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import tifffile
import torch
import zarr

from render_for_ink import digest, load, render
from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.checkpoint import load_model_state
from vesuvius.ink_detection.models.model import make_model


SIDE = 128
DEPTH = 17


def tile_starts(length):
    last = length - SIDE
    return [*range(0, last, SIDE // 2), last]


def normalize(patch, percentile_bounds):
    values = patch.astype(np.float32)
    lo, hi = np.percentile(values, percentile_bounds)
    clipped = np.clip(values, lo, hi)
    center = np.median(clipped)
    mad = 1.4826 * np.median(np.abs(clipped - center))
    scale = next((value for value in (mad, values.std(dtype=np.float64), (hi - lo) / 2) if value >= 1e-6), 1.0)
    return ((clipped - center) / scale).astype(np.float32)


def load_reader(checkpoint, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = InkConfig.from_mapping(saved['config'])
    normalization = saved['config']['image_normalization']
    if tuple(config.model.crop_size) != (DEPTH, SIDE, SIDE) or normalization['mode'] != 'robust_mad':
        raise ValueError('Use a released 9 µm hybrid checkpoint with 17 × 128 × 128 patches and robust MAD.')
    model = make_model(config)
    load_model_state(model, saved['model'])
    limits = normalization.get('percentile_lower', 1), normalization.get('percentile_upper', 99)
    return model.eval().to(device), limits


def predict(model, limits, stack, direction, device):
    if len(stack.shape) != 3 or stack.shape[0] < DEPTH or min(stack.shape[1:]) < SIDE or stack.dtype != np.uint8:
        raise ValueError('Expected a registered uint8 ZYX slab with at least 17 × 128 × 128 samples.')
    depth, height, width = stack.shape
    first = depth // 2 - DEPTH // 2
    axis = np.hanning(SIDE)
    weight = np.maximum(0.001, np.outer(axis, axis)).astype(np.float32)
    orientations = (direction,) if direction != 'both' else ('forward', 'reverse')
    sums = np.zeros((len(orientations), height, width), dtype=np.float32)
    mass = np.zeros((height, width), dtype=np.float32)
    patches, regions = [], []

    def add_batch():
        if not patches:
            return
        with torch.inference_mode():
            prediction = model(torch.from_numpy(np.stack(patches)[:, None]).to(device))
            if isinstance(prediction, dict):
                prediction = prediction['ink']
            if isinstance(prediction, (tuple, list)):
                prediction = prediction[0]
            probabilities = prediction.sigmoid().squeeze(1).float().cpu().numpy()
        if probabilities.shape != (len(patches), SIDE, SIDE) or not np.isfinite(probabilities).all():
            raise ValueError('Checkpoint returned invalid ink scores.')
        for index, (ys, xs, mask) in enumerate(regions):
            local_weight = weight * mask
            mass[ys, xs] += local_weight
            for orientation, _ in enumerate(orientations):
                sums[orientation, ys, xs] += probabilities[index * len(orientations) + orientation] * local_weight
        patches.clear()
        regions.clear()

    for y, x in product(tile_starts(height), tile_starts(width)):
        ys, xs = slice(y, y + SIDE), slice(x, x + SIDE)
        slab = np.asarray(stack[first:first + DEPTH, ys, xs])
        mask = slab[DEPTH // 2] != 0
        if not mask.any():
            continue
        values = normalize(slab, limits)
        patches.extend(values if name == 'forward' else values[::-1] for name in orientations)
        regions.append((ys, xs, mask))
        if len(regions) == 4:
            add_batch()
    add_batch()
    if not mass.any():
        raise ValueError('The surface contains no usable CT samples.')
    return {name: np.divide(output, mass, where=mass > 0, out=np.zeros_like(output))
            for name, output in zip(orientations, sums, strict=True)}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--surface', type=Path, help='existing UINT8 OME-Zarr stack')
    source.add_argument('--calibration', type=Path, help='qualified renderer calibration report')
    parser.add_argument('--recipe', type=Path, help='render recipe required with calibration')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--direction', choices=('forward', 'reverse', 'both'), default='both')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    args = parser.parse_args()
    if (args.recipe is None) != (args.calibration is None):
        parser.error('--recipe and --calibration must be supplied together')
    if args.recipe:
        recipe = load(args.recipe)
        if not 8.0 <= float(recipe['voxel_um']) <= 10.0:
            parser.error('This checkpoint expects an approximately 9 µm surface stack')
        if float(recipe['slice_step']) != 1.0 or float(recipe['pixels_per_voxel']) != 1.0:
            parser.error('The rendered stack must preserve isotropic native spacing')
    output = args.output.resolve()
    model, limits = load_reader(args.checkpoint, args.device)
    output.mkdir(parents=True, exist_ok=False)
    surface = args.surface.resolve() if args.surface else output / 'surface.zarr'
    if args.calibration:
        config = output / 'renderer-config'
        config.mkdir()
        os.environ['VC3D_CONFIG_DIR'] = str(config)
        os.environ['XDG_CACHE_HOME'] = str(config)
        render(args.calibration, args.recipe, surface)
    array = zarr.open_group(str(surface), mode='r', use_consolidated=False)['0']
    scores = predict(model, limits, array, args.direction, args.device)
    files = {}
    for direction, values in scores.items():
        path = output / f'ink-{direction}.tif'
        image = np.rint(values * 255).astype(np.uint8)
        tifffile.imwrite(path, image, photometric='minisblack')
        if not np.array_equal(tifffile.imread(path), image):
            raise ValueError(f'Prediction readback failed: {path.name}')
        files[path.name] = digest(path)
    first = array.shape[0] // 2 - DEPTH // 2
    report = {'surface': str(surface), 'shape_zyx': array.shape,
              'checkpoint_sha256': digest(args.checkpoint), 'source_layers': list(range(first, first + DEPTH)),
              'calibration_sha256': digest(args.calibration) if args.calibration else None,
              'recipe_sha256': digest(args.recipe) if args.recipe else None, 'ink_tiffs': files}
    (output / 'ink-provenance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
