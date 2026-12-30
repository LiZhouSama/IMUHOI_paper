#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Bump slots_c1 -> 8 on gp3 (A100 40GB at 70% util, 28GB free) and slots_c2 -> 4 on gp2 (L4 23GB, 16.6GB free)."""
from __future__ import annotations
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import colab_xfer  # noqa: E402

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
QDIR = WS / CAMP_REL / "queue"
RQ = f"/content/IMUHOI_gppaper/{CAMP_REL}/queue"

colab_xfer._put_bytes("gp3", f"{RQ}/slots_c1", b"8\n")
(QDIR / "slots_c1").write_text("8\n")
colab_xfer._put_bytes("gp2", f"{RQ}/slots_c2", b"5\n")
(QDIR / "slots_c2").write_text("5\n")
print("Updated slots_c1=8 on gp3 and slots_c2=5 on gp2!")
