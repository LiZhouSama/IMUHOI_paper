#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
from __future__ import annotations
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import colab_xfer  # noqa: E402

vm, rel = sys.argv[1], sys.argv[2]
raw = colab_xfer._get_bytes(vm, f"/content/IMUHOI_gppaper/{rel}")
print(raw.decode("utf-8", errors="replace")[-4000:])
