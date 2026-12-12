"""
setup_cython.py

Build script for the Cython-optimized shanten calculator.

Usage:
    python setup_cython.py build_ext --inplace
    
This creates shanten_cython.cpython-*.so (or .pyd on Windows)
in the src/env/ directory.
"""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np
import sys
import os


def get_extensions():
    """Create the Cython extension definition."""
    extensions = [
        Extension(
            name="src.env.shanten_cython",
            sources=["src/env/shanten_cython.pyx"],
            include_dirs=[np.get_include()],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
            extra_compile_args=[
                "-O3",
                "-ffast-math",
                "-march=native",
            ] if sys.platform != "win32" else [
                "/O2",
                "/arch:AVX2",
            ],
        )
    ]
    return extensions


if __name__ == "__main__":
    # Verify Cython is installed
    try:
        import Cython
        print(f"✅ Cython version: {Cython.__version__}")
    except ImportError:
        print("❌ Cython not installed. Install with: pip install cython")
        sys.exit(1)
    
    # Verify NumPy is installed
    try:
        print(f"✅ NumPy version: {np.__version__}")
    except ImportError:
        print("❌ NumPy not installed. Install with: pip install numpy")
        sys.exit(1)
    
    print("\n🔨 Building Cython extension...")
    
    setup(
        name="mahjong_shanten_cython",
        ext_modules=cythonize(
            get_extensions(),
            compiler_directives={
                "language_level": "3",
                "boundscheck": False,
                "wraparound": False,
                "cdivision": True,
                "embedsignature": True,
            },
            annotate=False,  # Set to True to generate HTML annotation
        ),
    )
    
    print("\n✅ Build complete!")
    print("   The optimized module is now available at: src/env/shanten_cython.*.so")