"""Plaintext SURF response maps; encrypted specification: surf_fhe.py."""

import math

import numpy as np
from scipy.signal import convolve2d

FILTER_SIZES = (9, 15, 21)
DXY_WEIGHT = 0.9


def image_side(n):
    # Sizes 256, 1024 and 4096 are 16x16, 32x32 and 64x64 row-major images.
    side = math.isqrt(n)
    if side * side != n or side < 16 or side % 16:
        raise ValueError("Expected a square image with side 16, 32, 64, ... (n = side^2).")
    return side


def make_input(n=256):
    side = image_side(n)
    s = side / 16   # the blob and square scale with the image; side 16 is the base layout
    rows, cols = np.indices((side, side))
    blob = np.exp(-((rows - 5 * s)**2 + (cols - 5 * s)**2) / (8 * s * s))
    square = (rows >= 9 * s) & (rows < 13 * s) & (cols >= 9 * s) & (cols < 13 * s)
    noise = np.random.default_rng(0).random((side, side))
    # The same blob, square and seeded noise are used for every benchmark backend.
    return (0.1 + 0.6 * blob + 0.2 * square + 0.05 * noise).ravel()


def as_image(signal):
    x = np.asarray(signal)
    if x.ndim != 1 or np.iscomplexobj(x):
        raise ValueError("Expected a real image flattened to one dimension.")
    side = image_side(x.size)
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        x = x.astype(np.float64)
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Pixel intensities must be finite and in [0, 1].")
    return x.reshape(side, side)


def filter_vectors(filter_size=9):
    # Bay et al., Sec. 3: grow the box lobes to approximate Gaussian second derivatives.
    if filter_size not in FILTER_SIZES:
        raise ValueError(f"filter_size must be one of {FILTER_SIZES}.")
    lobe, radius = filter_size // 3, filter_size // 2
    band = np.zeros(filter_size)
    band[radius - lobe + 1:radius + lobe] = 1
    second = np.ones(filter_size)
    second[lobe:2 * lobe] = -2
    mixed = np.zeros(filter_size)
    mixed[radius - lobe:radius] = 1
    mixed[radius + 1:radius + lobe + 1] = -1
    return band, second, mixed


def box_filters(filter_size=9):
    band, second, mixed = filter_vectors(filter_size)
    # Normalize each Hessian filter by its full support area, including zero entries.
    area = filter_size**2
    return (np.outer(band, second) / area, np.outer(second, band) / area,
            np.outer(mixed, mixed) / area)


def hessian_components(signal, filter_size=9):
    image = as_image(signal)
    # Zero extension matches the encrypted masks; no pixel wraps across an image edge.
    return tuple(convolve2d(image, mask.astype(image.dtype), mode="same",
                            boundary="fill", fillvalue=0)
                 for mask in box_filters(filter_size))


def hessian_response(signal, filter_size=9, response="det"):
    dxx, dyy, dxy = hessian_components(signal, filter_size)
    if response == "trace":
        return (dxx + dyy).ravel()
    if response != "det":
        raise ValueError("response must be 'det' or 'trace'.")
    # Bay et al., Eq. 2: det(H) = Dxx*Dyy - (0.9*Dxy)^2.
    weighted_dxy = dxy * np.asarray(DXY_WEIGHT, dtype=dxy.dtype)
    return (dxx * dyy - weighted_dxy * weighted_dxy).ravel()


def scale_space(signal):
    # Shortell, Sec. 5: compute response maps before comparing candidate keypoints.
    shape = as_image(signal).shape
    return np.stack([hessian_response(signal, size).reshape(shape)
                     for size in FILTER_SIZES])


def keypoint_candidates(responses, threshold=1e-4, border=1):
    """Return (filter_size, row, column, score) candidates after decryption."""
    maps = np.asarray(responses, dtype=float)
    if (maps.ndim != 3 or maps.shape[0] != len(FILTER_SIZES) or maps.shape[1] != maps.shape[2]
            or not np.isfinite(maps).all()):
        raise ValueError("Expected three finite square determinant maps, ordered 9,15,21.")
    side = maps.shape[1]
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative.")
    if not isinstance(border, int) or border < 1:
        raise ValueError("border must be a positive integer.")
    candidates = []
    # Bay et al., Sec. 3: retain strict 3x3x3 maxima; subpixel interpolation is omitted.
    for row in range(border, side - border):
        for col in range(border, side - border):
            neighbors = maps[:, row - 1:row + 2, col - 1:col + 2].copy().ravel()
            score = neighbors[13]
            neighbors[13] = -np.inf
            if score > threshold and score > neighbors.max():
                candidates.append((FILTER_SIZES[1], row, col, float(score)))
    return candidates


if __name__ == "__main__":
    image = make_input()
    response = hessian_response(image).reshape(16, 16)
    print("SURF determinant range:", response.min(), response.max())
    print("Candidate keypoints:", keypoint_candidates(scale_space(image)))
