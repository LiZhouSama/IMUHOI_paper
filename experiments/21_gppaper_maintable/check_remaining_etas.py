#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Inspect exact current epoch / total epochs of all remaining active jobs via REST."""
from __future__ import annotations
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import colab_xfer  # noqa: E402

CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"

# 1. Check OT logs on gp1, gp2, gp3
OT_JOBS = [
    ("gp1", "imhd_ot_full"),
    ("gp1", "pahoi_ot_full"),
    ("gp2", "omomo_ot_full"),
    ("gp2", "pahoi_ot_imuhoi3b"),
    ("gp3", "hodome_ot_full"),
]
for vm, jid in OT_JOBS:
    try:
        raw = colab_xfer._get_bytes(vm, f"/content/IMUHOI_gppaper/{CAMP_REL}/queue/logs/{jid}.log")
        txt = raw[-8192:].decode("utf-8", errors="ignore")
        m = re.findall(r"(\d+)/(\d+)", txt)
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        tail = lines[-1][-90:] if lines else "empty"
        print(f"[OT] {vm} {jid:20s}: {tail}")
    except Exception as exc:
        print(f"[OT] {vm} {jid:20s}: err={exc}")

# 2. Check total epochs in config.yaml for gp3 baselines
GP3_COMPS = [
    ("behave", "globalpose"),
    ("hodome", "tip"),
    ("imhd", "tip"),
    ("imhd", "transpose"),
    ("pahoi", "tip"),
    ("pahoi", "transpose"),
]
for ds, m in GP3_COMPS:
    try:
        cfg_raw = colab_xfer._get_bytes("gp3", f"/content/IMUHOI_gppaper/{CAMP_REL}/comparisons/{ds}/{m}/config.yaml")
        cfg_txt = cfg_raw.decode("utf-8", errors="ignore")
        m_ep = re.search(r"^epochs:\s*(\d+)", cfg_txt, re.M)
        tot = int(m_ep.group(1)) if m_ep else 1
        hist_raw = colab_xfer._get_bytes("gp3", f"/content/IMUHOI_gppaper/{CAMP_REL}/comparisons/{ds}/{m}/history.jsonl")
        ep = len([ln for ln in hist_raw.decode("utf-8", errors="ignore").splitlines() if ln.strip()])
        print(f"[GP3] {ds}_{m:12s}: {ep}/{tot} ({100.0*ep/max(1,tot):.1f}%)")
    except Exception as exc:
        print(f"[GP3] {ds}_{m:12s}: err={exc}")
