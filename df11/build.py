"""Compiles fish_df11.cu into fish_df11.so next to it. Needs nvcc and torch, no GPU.   python build.py"""
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")      # Hopper only
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]      # ninja of this environment
from torch.utils.cpp_extension import load  # noqa: E402

t = time.time()
m = load("fish_df11", [f"{HERE}/fish_df11.cu"], extra_cuda_cflags=["-O3"], build_directory=tempfile.mkdtemp())
shutil.copy(m.__file__, f"{HERE}/fish_df11.so")
print(f"built {HERE}/fish_df11.so in {time.time() - t:.0f} s")
