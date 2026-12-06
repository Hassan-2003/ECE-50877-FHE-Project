"""HOG kernel spec for Scripts/run_kernel_test.py (plaintext reference: hog.py)."""

import numpy as np

import hog
from mlir_builder import Kernel

SIZES = [256, 1024, 4096]   # 16x16, 32x32 and 64x64 images
TOL = 1e-3
CASES = {
    "grad_x": dict(stage="grad_x"),
    "grad_y": dict(stage="grad_y"),
    "magnitude_sq": dict(stage="magnitude_sq"),
    "histogram_poly": dict(stage="histogram_poly"),
    "descriptor_poly": dict(stage="descriptor_poly"),
}


def make_input(n):
    return hog.make_input(n)


def plaintext(x, stage="grad_x"):
    return hog.features(x, stage)


def _gradients(k, side):
    rows, cols = np.indices((side, side))
    # Dalal-Triggs, Sec. 6.2: move the two neighbors into each packed pixel's slot.
    gx = k.sub(k.rotate(k.input, 1), k.rotate(k.input, -1))
    gy = k.sub(k.rotate(k.input, side), k.rotate(k.input, -side))
    gx = k.mul_const(gx, ((cols > 0) & (cols < side - 1)).ravel())
    gy = k.mul_const(gy, ((rows > 0) & (rows < side - 1)).ravel())
    return gx, gy


def _window(k, x, side, size, sign):
    # sign=1 sums a size x size window into its top-left slot; sign=-1 copies that slot back.
    steps = [2**i for i in range(int(np.log2(size)))]
    for shift in steps + [side * s for s in steps]:
        x = k.add(x, k.rotate(x, sign * shift))
    return x


def _pack_bin(k, cell_sums, bin_index, side):
    offset = (bin_index // 3) * side + bin_index % 3
    mask = np.zeros((side, side))
    # Bin b of every cell sits at its anchor + offset, matching hog.bin_slots().
    mask[bin_index // 3::hog.CELL_SIZE, bin_index % 3::hog.CELL_SIZE] = (
        hog.VOTE_SCALE / hog.CELL_SIZE**2)
    return k.mul_const(k.rotate(cell_sums, -offset), mask.ravel())


def mlir(n, stage="grad_x"):
    side = hog.image_side(n)
    if stage not in hog.STAGES:
        raise ValueError(f"stage must be one of {hog.STAGES}.")
    k = Kernel(n, "hog")
    gx, gy = _gradients(k, side)
    if stage == "grad_x":
        return k.build(gx)
    if stage == "grad_y":
        return k.build(gy)
    if stage == "magnitude_sq":
        return k.build(k.add(k.mul(gx, gx), k.mul(gy, gy)))

    histogram = None
    for index, angle in enumerate(hog.ANGLES):
        # Our polynomial substitutes for Shortell's angle/magnitude histogram stage.
        projection = k.add(k.mul_const(gx, np.cos(angle) / 2),
                           k.mul_const(gy, np.sin(angle) / 2))
        square = k.mul(projection, projection)
        votes = k.mul(square, square)
        cell_sums = _window(k, votes, side, hog.CELL_SIZE, 1)
        term = _pack_bin(k, cell_sums, index, side)
        histogram = term if histogram is None else k.add(histogram, term)
    if stage == "histogram_poly":
        return k.build(histogram)

    # Dalal's normalization stage starts with the squared norm of each block's 36 bins.
    block = hog.CELL_SIZE * hog.BLOCK_CELLS
    sumsq = _window(k, k.mul(histogram, histogram), side, block, 1)
    anchors = np.zeros((side, side))
    anchors[::block, ::block] = 1 / hog.NORM_CENTER
    # The anchor mask also applies the 1/NORM_CENTER scaling.
    t = _window(k, k.mul_const(sumsq, anchors.ravel()), side, block, -1)
    t = k.add_const(t, -hog.NORM_SUMSQ_MAX / 2 / hog.NORM_CENTER)
    t2 = k.mul(t, t)
    scale = 1 / np.sqrt(hog.NORM_CENTER)
    # Our bounded quadratic matches hog.inverse_sqrt_polynomial(); constants are public.
    linear = k.mul_const(t, -0.5 * scale)
    quadratic = k.mul_const(t2, 0.375 * scale)
    inverse_norm = k.add_const(k.add(linear, quadratic), scale)
    return k.build(k.mul(histogram, inverse_norm))
