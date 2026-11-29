"""Triton SSD kernels (loaded only by the explicitly selected CUDA backend)."""
from .compat import apply_compat

apply_compat()
from .ssd_combined import mamba_chunk_scan_combined
