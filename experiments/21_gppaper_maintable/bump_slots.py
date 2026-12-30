#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Update dynamic slot counts on gp1 (3), gp2 (3), gp3 (4) via stateless REST PUT."""
from __future__ import annotations
import subprocess
import tempfile
from colab_cli.common import state
from colab_cli.contents import ContentsClient

CAMP_REL = "outputs/IMUHOI++/RNN_cano/gppaper_maintable_20261204"
UPDATES = [("gp1", "c3", 3), ("gp2", "c2", 3), ("gp3", "c1", 4)]

for vm, lane, slots in UPDATES:
    subprocess.run(["/home/l/.local/bin/colab", "status", "-s", vm], stdin=subprocess.DEVNULL, capture_output=True)
    sess = state.get_session(vm)
    if sess is None:
        continue
    cli = ContentsClient(sess)
    with tempfile.NamedTemporaryFile("w", delete=False) as tf:
        tf.write(f"{slots}\n")
        tmp_path = tf.name
    cli.upload(tmp_path, f"content/IMUHOI_gppaper/{CAMP_REL}/queue/slots_{lane}")
    print(f"[{vm}] updated slots_{lane} = {slots}")
