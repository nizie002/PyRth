import os
import sys

from setuptools import Extension, setup


extensions = []
if (
    sys.platform.startswith("linux")
    and sys.implementation.name == "cpython"
    and os.environ.get("PYRTH_FFTW") != "0"
):
    extensions.append(
        Extension(
            "PyRth._bayesian_fftw",
            ["PyRth/_bayesian_fftw.c"],
            libraries=["dl", "m"],
            extra_compile_args=["-std=c11", "-fno-fast-math", "-ffp-contract=off", "-pthread"],
            extra_link_args=["-pthread"],
            optional=True,
        )
    )

setup(ext_modules=extensions)
