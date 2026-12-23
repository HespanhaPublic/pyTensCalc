"""Scalarized C backend: generated C code (``c_backend.py``), compiled with the system C compiler
and loaded with ctypes."""

from .c_backend import COptions, build_c, compile_c, generate_c, load_c

__all__ = ["COptions", "build_c", "compile_c", "generate_c", "load_c"]
