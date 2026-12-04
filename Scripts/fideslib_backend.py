"""
FIDESlib (CUDA GPU CKKS) backend for run_kernel_test.py.

MLIR -> (heir-opt --mlir-to-ckks, --scheme-to-openfhe; heir-translate --emit-openfhe-pke)
-> fideslib_emitter -> CMake build against an installed FIDESlib -> run the binary, which
reports its own timings, peak host RSS and GPU memory.

Needs an NVIDIA GPU, nvcc, cmake, and FIDESlib installed (see FIDESLIB_PREFIX below). Without
them available() says why and the runner skips this backend; `--emit-fideslib DIR` still
writes the generated sources.
"""
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

import fideslib_emitter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEIR_DIR = os.path.join(ROOT, "env", "venv", "lib", "python3.12", "site-packages", "heir")
# Install prefix of FIDESlib (contains share/fideslib/cmake). Override with $FIDESLIB_PREFIX.
PREFIX = os.environ.get("FIDESLIB_PREFIX", os.path.join(ROOT, "env", "fideslib"))
# FIDESlib's own patched OpenFHE 1.6.1 (linked statically into the kernel; never env/openfhe).
OPENFHE_PREFIX = os.environ.get("FIDESLIB_OPENFHE_PREFIX", os.path.join(PREFIX, "openfhe"))

# fideslib::fideslib carries the static fideslib.a, the patched OpenFHE archives and the CUDA
# runtime, but not the OpenFHE include dirs its public headers need (constants-defs.h, ...).
CMAKE = """cmake_minimum_required(VERSION 3.25.2)
set(CMAKE_CXX_STANDARD 20)
project(kernel LANGUAGES CXX)
find_package(fideslib REQUIRED CONFIG)
find_package(OpenFHE 1.6.1 EXACT REQUIRED CONFIG PATHS ${FIDESLIB_OPENFHE_PREFIX} NO_DEFAULT_PATH)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIDESLIB_CXX_FLAGS}")
add_executable(kernel kernel.cpp)
target_include_directories(kernel PRIVATE ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
                           ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
target_link_libraries(kernel PRIVATE fideslib::fideslib CUDA::cudart)   # cudart for its headers
# RPATH, not RUNPATH: the CUDA runtime found at build time must win over LD_LIBRARY_PATH
# (which may carry another libcudart, e.g. a GPGPU-Sim one).
target_link_options(kernel PRIVATE -Wl,--disable-new-dtags)
"""


def _fideslib_cxx():
    """The C++ compiler FIDESlib was built with (fideslib.a has LTO objects, so the kernel must
    use the same one). It has to be set before project(), hence on the cmake command line."""
    for dirpath, _, files in os.walk(PREFIX):
        if "fideslibConfig.cmake" in files:
            txt = open(os.path.join(dirpath, "fideslibConfig.cmake")).read()
            m = re.search(r'set\(FIDESLIB_CXX_COMPILER "([^"]+)"\)', txt)
            if m:
                return shutil.which(m.group(1)) or m.group(1)
    return None


def available():
    """Reason string if the backend cannot run here, else None."""
    for tool in ("nvcc", "cmake"):
        if not shutil.which(tool):
            return f"{tool} not found"
    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
        return "no NVIDIA GPU visible"
    if not os.path.isdir(PREFIX):
        return f"FIDESlib not installed at {PREFIX} (set FIDESLIB_PREFIX)"
    return None


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed:\n{(r.stdout + r.stderr)[-2500:]}")
    return r.stdout


def emit_source(mlir_str, num_inputs=None):
    """MLIR string -> complete FIDESlib C++ program text (needs no GPU)."""
    if num_inputs is None:
        num_inputs = len(re.findall(r"\{secret\.secret\}", mlir_str))
    if num_inputs < 1:
        raise ValueError("MLIR must declare at least one secret input")
    mlir_str = re.sub(r"func\.func @\w+", "func.func @kernel", mlir_str, count=1)
    opt, translate = (os.path.join(HEIR_DIR, b) for b in ("heir-opt", "heir-translate"))
    ckks = _run([opt, "--canonicalize", "--mlir-to-ckks"], input=mlir_str)
    ofhe = _run([opt, "--scheme-to-openfhe=entry-function=kernel"], input=ckks)
    cpp = _run([translate, "--emit-openfhe-pke"], input=ofhe)
    return fideslib_emitter.emit_fideslib(cpp, "kernel", num_inputs=num_inputs)


def run_fideslib(mlir_str, *inputs):
    """Same contract as run_fhe: (y, timings, op_counts, mem_bytes)."""
    if len(inputs) == 1 and isinstance(inputs[0], (tuple, list)):
        inputs = tuple(inputs[0])
    elif len(inputs) > 1 and all(np.isscalar(v) for v in inputs):
        inputs = (np.asarray(inputs),)
    vectors = tuple(np.asarray(v).ravel() for v in inputs)
    if not vectors or any(len(v) != len(vectors[0]) for v in vectors):
        raise ValueError("expected equally sized encrypted input vectors")
    work = tempfile.mkdtemp(prefix="fideslib_")
    try:
        t0 = time.perf_counter()
        src = emit_source(mlir_str, num_inputs=len(vectors))
        open(os.path.join(work, "kernel.cpp"), "w").write(src)
        open(os.path.join(work, "CMakeLists.txt"), "w").write(CMAKE)
        cxx = _fideslib_cxx()
        _run(["cmake", "-S", work, "-B", os.path.join(work, "build"),
              f"-DCMAKE_PREFIX_PATH={PREFIX}", f"-DFIDESLIB_OPENFHE_PREFIX={OPENFHE_PREFIX}",
              "-DCMAKE_BUILD_TYPE=Release"] + ([f"-DCMAKE_CXX_COMPILER={cxx}"] if cxx else []))
        _run(["cmake", "--build", os.path.join(work, "build"), "-j"])
        t_compile = time.perf_counter() - t0

        inp = os.path.join(work, "in.txt")
        with open(inp, "w") as fh:
            fh.write(f"{len(vectors[0])}\n")
            for vector in vectors:
                fh.write(" ".join(repr(float(v)) for v in vector) + "\n")
        out = _run([os.path.join(work, "build", "kernel"), inp])
        res = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
        y = np.array([float(v) for v in res["y"].split()], dtype=float)[:len(vectors[0])]
        tm = dict(fhe_time_s=float(res["fhe_time_s"]), compile_s=t_compile,
                  setup_s=float(res["setup_s"]), encrypt_s=float(res["encrypt_s"]),
                  decrypt_s=float(res["decrypt_s"]))
        counts = _count_ops(src)
        return y, tm, counts, int(res["peak_rss"]) + int(res["gpu_bytes"])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _count_ops(src):
    """Static counts of cc-> calls in the generated kernel body (loops unrolled by HEIR's
    omp-for over rotations are counted per source occurrence, so rotation counts are lower
    bounds for kernels that use them)."""
    body = src.split("__preprocessing(", 1)[1].split("__encrypt__arg0(", 1)[0]
    counts = {}
    for name in re.findall(r"\bcc->(\w+)\(", body):
        if name != "GetRingDimension":
            counts[name] = counts.get(name, 0) + 1
    return counts
