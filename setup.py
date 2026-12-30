"""Build the optional CPU extension on Linux and macOS wheel builders.

A plain build requires no compiler. Set MERIDIAN_BUILD_HOST=1 to build
both the portable code and the ahead-of-time kernels with OpenMP.
The extension consumes PEP 3118 buffers; it does not use the NumPy ABI.
"""

from __future__ import annotations

import os
import platform
import sys

from setuptools import Extension, setup


def _macos_libomp_prefix() -> str | None:
    for env_key in ("LIBOMP_PREFIX", "HOMEBREW_PREFIX"):
        val = os.environ.get(env_key, "").strip()
        if not val:
            continue
        cand = val if env_key == "LIBOMP_PREFIX" else os.path.join(val, "opt", "libomp")
        if os.path.isfile(os.path.join(cand, "include", "omp.h")):
            return cand
    for cand in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
        if os.path.isfile(os.path.join(cand, "include", "omp.h")):
            return cand
    return None


def build_options():
    if os.environ.get("MERIDIAN_BUILD_HOST") != "1":
        return {}
    limited = sys.version_info >= (3, 11)
    flags = [
        "-std=c++20", "-O3", "-g0", "-fvisibility=hidden",
        "-fno-strict-aliasing", "-fno-math-errno", "-ffp-contract=off",
    ]
    link_args: list[str] = []
    if sys.platform == "darwin":
        prefix = _macos_libomp_prefix()
        if prefix is None:
            raise RuntimeError(
                "MERIDIAN_BUILD_HOST=1 on macOS requires libomp (`brew install libomp` or set LIBOMP_PREFIX)."
            )
        flags.extend(["-Xpreprocessor", "-fopenmp", "-Wno-pass-failed", f"-I{os.path.join(prefix, 'include')}"])
        link_args.extend([f"-L{os.path.join(prefix, 'lib')}", "-lomp"])
    else:
        flags.append("-fopenmp")
        link_args.append("-fopenmp")
        if platform.machine() == "x86_64":
            flags.append("-mprefer-vector-width=512")
    extension = Extension(
        "meridian._host._accelerator",
        ["src/meridian/_host/accelerator.cpp"],
        language="c++",
        extra_compile_args=flags,
        extra_link_args=link_args,
        define_macros=[("Py_LIMITED_API", "0x030B0000")] if limited else [],
        py_limited_api=limited,
    )
    options = {"bdist_wheel": {"py_limited_api": "cp311"}} if limited else {}
    return dict(ext_modules=[extension], options=options)


setup(**build_options())
