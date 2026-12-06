"""Plaintext HOG stages and classical comparison; encrypted specification: hog_fhe.py."""

import numpy as np

import surf

CELL_SIZE = 8
BLOCK_CELLS = 2   # a block is 2x2 cells (16x16 pixels), normalized on its own
BINS = 9
STAGES = ("grad_x", "grad_y", "magnitude_sq", "histogram_poly", "descriptor_poly")
ANGLES = np.arange(BINS) * np.pi / BINS
VOTE_SCALE = 8 / (3 * BINS)
NORM_EPS = 0.25
# Our normalization polynomial covers sum(h*h) in [0,35/648] over one block of any allowed image.
NORM_SUMSQ_MAX = 35 / 648
NORM_CENTER = NORM_EPS**2 + NORM_SUMSQ_MAX / 2
image_side = surf.image_side


def make_input(n=256):
    # Match SURF's synthetic image so the image-kernel experiments share an input.
    return surf.make_input(n)


def as_image(signal):
    return surf.as_image(signal)


def bin_slots(side):
    # Each cell keeps its nine bins as a 3x3 grid in its top-left pixels (9 rotations to pack).
    cells = side // CELL_SIZE
    cy, cx, b = np.indices((cells, cells, BINS))
    return (CELL_SIZE * cy + b // 3) * side + CELL_SIZE * cx + b % 3


def _pack(hist):
    side = hist.shape[0] * CELL_SIZE
    result = np.zeros(side * side, dtype=hist.dtype)
    result[bin_slots(side)] = hist
    return result


def unpack(packed):
    """Packed output of a descriptor stage -> (cell rows, cell columns, bins)."""
    return np.asarray(packed)[bin_slots(surf.image_side(len(packed)))]


def _per_block(hist, fn):
    """Apply fn to the flat 36 values of every non-overlapping 2x2-cell block."""
    cells = hist.shape[0]
    b = cells // BLOCK_CELLS
    blocks = hist.reshape(b, BLOCK_CELLS, b, BLOCK_CELLS, BINS).transpose(0, 2, 1, 3, 4)
    out = np.empty_like(blocks)
    for by in range(b):
        for bx in range(b):
            out[by, bx] = fn(blocks[by, bx].ravel()).reshape(BLOCK_CELLS, BLOCK_CELLS, BINS)
    return out.transpose(0, 2, 1, 3, 4).reshape(hist.shape)


def gradients(signal):
    image = as_image(signal)
    gx, gy = np.zeros_like(image), np.zeros_like(image)
    # Dalal-Triggs, Sec. 6.2: centered differences with the [-1,0,1] derivative mask.
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]
    # Undefined normal derivatives stay zero at the outer rows and columns.
    return gx, gy


def polynomial_histograms(signal):
    gx, gy = gradients(signal)
    angles = ANGLES.astype(gx.dtype)
    # Our CKKS variant replaces Dalal's magnitude/angle votes with smooth cos^4 energy.
    projection = (gx[..., None] * np.cos(angles) + gy[..., None] * np.sin(angles)) / 2
    square = projection * projection
    votes = square * square * np.asarray(VOTE_SCALE, dtype=gx.dtype)
    # Dalal-Triggs, Sec. 6.3: collect nine unsigned directions in each 8x8 cell.
    cells = gx.shape[0] // CELL_SIZE
    return votes.reshape(cells, CELL_SIZE, cells, CELL_SIZE, BINS).mean(axis=(1, 3))


def inverse_sqrt_polynomial(sumsq):
    s = np.asarray(sumsq)
    t = (s - np.asarray(NORM_SUMSQ_MAX / 2, dtype=s.dtype)) / np.asarray(
        NORM_CENTER, dtype=s.dtype)
    # Our quadratic approximates 1/sqrt(eps^2+s); its relative error is below 0.98%.
    return (1 - t / 2 + 3 * t * t / 8) / np.asarray(np.sqrt(NORM_CENTER), dtype=s.dtype)


def features(signal, stage="grad_x"):
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}.")
    if stage in ("grad_x", "grad_y", "magnitude_sq"):
        gx, gy = gradients(signal)
        if stage == "grad_x":
            return gx.ravel()
        if stage == "grad_y":
            return gy.ravel()
        return (gx * gx + gy * gy).ravel()

    hist = polynomial_histograms(signal)
    if stage == "descriptor_poly":
        # Dalal's block-normalization stage is approximated without secret sqrt/division.
        hist = _per_block(hist, lambda h: h * inverse_sqrt_polynomial(np.dot(h, h)))
    return _pack(hist)


def classical_histograms(signal, spatial_interpolation=True):
    gx, gy = gradients(signal)
    side = gx.shape[0]
    cells = side // CELL_SIZE
    # Dalal-Triggs, Sec. 6.3: exact magnitude and unsigned angle for the comparison.
    magnitude = np.hypot(gx, gy) / 2
    angle = np.mod(np.arctan2(gy, gx), np.pi) * BINS / np.pi
    lower = np.floor(angle).astype(int)
    fraction = angle - lower
    hist = np.zeros((cells, cells, BINS), dtype=gx.dtype)
    for row in range(side):
        for col in range(side):
            cell_list = [(row // CELL_SIZE, col // CELL_SIZE, 1.0)]
            if spatial_interpolation:
                cell_y = (row + 0.5) / CELL_SIZE - 0.5
                cell_x = (col + 0.5) / CELL_SIZE - 0.5
                y0, x0 = int(np.floor(cell_y)), int(np.floor(cell_x))
                cell_list = []
                for y in (y0, y0 + 1):
                    for x in (x0, x0 + 1):
                        if 0 <= y < cells and 0 <= x < cells:
                            weight = (1 - abs(cell_y - y)) * (1 - abs(cell_x - x))
                            cell_list.append((y, x, weight))
            for y, x, weight in cell_list:
                # Match the variant's public gradient gain and cell-average units.
                vote = magnitude[row, col] * weight / CELL_SIZE**2
                b, f = lower[row, col], fraction[row, col]
                hist[y, x, b % BINS] += vote * (1 - f)
                hist[y, x, (b + 1) % BINS] += vote * f
    return hist


def _l2_hys(h):
    # Dalal-Triggs, Sec. 6.4: L2-Hys normalizes, clips at 0.2, then normalizes again.
    h = h / np.sqrt(np.dot(h, h) + 1e-10)
    h = np.minimum(h, 0.2)
    return h / np.sqrt(np.dot(h, h) + 1e-10)


def classical_descriptor(signal):
    return _pack(_per_block(classical_histograms(signal), _l2_hys))


def exact_surrogate_descriptor(signal):
    # Keep the same votes and epsilon to isolate only the normalization approximation.
    return _pack(_per_block(polynomial_histograms(signal),
                            lambda h: h / np.sqrt(np.dot(h, h) + NORM_EPS**2)))


def approximation_errors(signal):
    histogram = features(signal, "histogram_poly")
    descriptor = features(signal, "descriptor_poly")
    return {
        "histogram_vs_classical": float(np.max(np.abs(histogram - _pack(classical_histograms(signal))))),
        "descriptor_vs_classical": float(np.max(np.abs(descriptor - classical_descriptor(signal)))),
        "normalization_only": float(np.max(np.abs(descriptor - exact_surrogate_descriptor(signal)))),
    }


if __name__ == "__main__":
    for name, error in approximation_errors(make_input()).items():
        print(f"{name}: {error:.6g}")
