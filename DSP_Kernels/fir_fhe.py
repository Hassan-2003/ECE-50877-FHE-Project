"""FIR filter kernel spec for Scripts/run_kernel_test.py (template for new kernels)."""
import numpy as np
from scipy.signal import firwin

import fir_filters as fir
from mlir_builder import Kernel

FS = 1000.0
NUM_TAPS = 101
SIZES = [128, 256, 512]
TOL = 1e-3          # max abs error allowed under CKKS (f32 + approximation)

CASES = {
    "lowpass": dict(kind="lowpass"),
    "highpass": dict(kind="highpass"),
    "bandpass": dict(kind="bandpass"),
}


def make_input(n, kind):
    x = np.random.default_rng(0).standard_normal(n)
    h = np.zeros(n)
    h[:NUM_TAPS] = coefficients(kind)
    return x, h

def plaintext(x, h):
    y = np.zeros_like(x)
    for tap in range(min(NUM_TAPS, len(h))):
        y[tap:] += h[tap] * x[:len(x) - tap]
    return y


def coefficients(kind):
    # Computed with scipy *outside* the encrypted kernel: public constants.
    if kind == "lowpass":
        return firwin(NUM_TAPS, 100, fs=FS, pass_zero="lowpass")
    if kind == "highpass":
        return firwin(NUM_TAPS, 200, fs=FS, pass_zero="highpass")
    return firwin(NUM_TAPS, [100, 200], fs=FS, pass_zero="bandpass")


def mlir(n):
    k = Kernel(n, "fir", secret_inputs=2)
    x, h = k.inputs
    acc = None
    selector = np.zeros(n)
    selector[0] = 1.0
    for tap in range(NUM_TAPS):
        # Select encrypted h[tap] and broadcast it to every packed slot.
        coeff = k.mul_const(k.rotate(h, tap), selector)
        stride = 1
        while stride < n:
            coeff = k.add(coeff, k.rotate(coeff, -stride))
            stride *= 2

        # The signal rotation is cyclic; clear wrapped samples and causal prehistory.
        valid = np.ones(n)
        valid[:tap] = 0.0
        term = k.mul(k.rotate(x, -tap), coeff)
        term = k.mul_const(term, valid)
        acc = term if acc is None else k.add(acc, term)
    return k.build(acc)
