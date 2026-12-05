"""Matched-filter cross-correlation with encrypted received and reference signals."""
import numpy as np

import cross_correlation as xc
from mlir_builder import Kernel

BARKER_CODE = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=float)
REF_LEN = len(BARKER_CODE)
SIZES = [128, 256, 512]
TOL = 1e-3
CASES = {"matched": {}}


def make_input(n):
    """Return equally sized received and reversed-reference coefficient vectors."""
    if n < REF_LEN:
        raise ValueError(f"input length {n} must be at least REF_LEN={REF_LEN}")

    reference = BARKER_CODE.copy()
    received = 0.25 * np.random.default_rng(0).standard_normal(n)
    delay = n // 4
    received[delay:delay + REF_LEN] += reference

    # matched_filter applies conj(reference[::-1]) as FIR coefficients.
    taps = np.zeros(n)
    taps[:REF_LEN] = np.conj(reference[::-1])
    return received, taps


def plaintext(received, taps):
    """Reference output using the same encrypted tap vector supplied to the kernel."""
    reference = np.conj(taps[:REF_LEN][::-1])
    return xc.matched_filter(received, reference)


def mlir(n):
    """Compute causal FIR output with both data vectors encrypted.

    Each encrypted tap is selected from slot zero, broadcast across the packed
    vector with rotate-and-add, multiplied by a shifted received vector, and
    summed. A public mask removes cyclic wraparound and causal prehistory.
    """
    if n < REF_LEN:
        raise ValueError(f"input length {n} must be at least REF_LEN={REF_LEN}")

    k = Kernel(n, "xcorr", secret_inputs=2)
    received, taps = k.inputs
    acc = None
    selector = np.zeros(n)
    selector[0] = 1.0
    mask = np.ones(n)

    for tap in range(REF_LEN):
        # rotate(taps, tap)[0] == taps[tap]; isolate that encrypted tap.
        coeff = k.mul_const(k.rotate(taps, tap), selector)
        stride = 1
        while stride < n:
            coeff = k.add(coeff, k.rotate(coeff, -stride))
            stride *= 2

        # y[i] includes x[i-tap] only for i >= tap.
        valid = mask.copy()
        valid[:tap] = 0.0
        term = k.mul(k.rotate(received, -tap), coeff)
        term = k.mul_const(term, valid)
        acc = term if acc is None else k.add(acc, term)

    return k.build(acc)
