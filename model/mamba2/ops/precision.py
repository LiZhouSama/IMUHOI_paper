"""Fix tl.dot precision locally (also keeps JIT cache keys precision-specific)."""
import os

import triton
import triton.language as tl

# Process-start override for reproducible precision comparisons. Unlike changing
# TRITON_F32_DEFAULT this changes the kernel's source hash in Triton 3.1.
DOT_PRECISION = os.environ.get("IMUHOI_SSD_PRECISION", "ieee").lower()
if DOT_PRECISION == "ieee":
    @triton.jit
    def ssd_dot(a, b):
        return tl.dot(a, b, input_precision="ieee")
elif DOT_PRECISION == "tf32":
    @triton.jit
    def ssd_dot(a, b):
        return tl.dot(a, b, input_precision="tf32")
else:
    raise ValueError("IMUHOI_SSD_PRECISION must be 'tf32' or 'ieee'")
