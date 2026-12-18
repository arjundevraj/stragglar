import os
import torch
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

here = os.path.dirname(os.path.abspath(__file__))
setup(
    name="stragglar_torch",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            name="stragglar_torch",
            sources=["stragglar.cu"],
            # math-library headers from the pip cuda_toolkit package
            include_dirs=[
                here,
                os.path.join(here, "..", "..", "code", "lazy"),
                *[p for p in [os.path.join(os.path.dirname(torch.__file__),
                              "..", "nvidia", "cu13", "include")] if os.path.isdir(p)],
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20", "-arch=" + os.environ.get("STRAGGLAR_ARCH", "sm_90"),
                         "--expt-relaxed-constexpr", "-diag-suppress=177"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
