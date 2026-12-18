"""Build the native ``prism._C`` extension.

CMake remains the canonical build for the standalone C++ tools; setuptools is
used here only so that ``pip install -e .`` produces an importable Python
package with the native kernels linked in.
"""

import platform
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ROOT = Path(__file__).parent
SOURCES = [
    "csrc/src/bindings.cpp",
    "csrc/src/matcher.cpp",
    "csrc/src/ops.cpp",
    "csrc/src/tensor.cpp",
    "csrc/src/weights.cpp",
    "csrc/src/engine.cpp",
]


def supports_avx2() -> bool:
    if platform.machine().lower() not in {"x86_64", "amd64", "i686"}:
        return False
    try:
        return "avx2" in Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return False


compile_args = ["-O3"]
if supports_avx2():
    compile_args.append("-mavx2")

extension = Pybind11Extension(
    "prism._C",
    SOURCES,
    include_dirs=["csrc/include"],
    cxx_std=17,
    extra_compile_args=compile_args,
)

setup(
    ext_modules=[extension],
    cmdclass={"build_ext": build_ext},
)
