#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
"""Pure-REST zero-kernel-touch remote text file reader via /api/contents."""
from __future__ import annotations

import base64
import sys
from pathlib import Path

WS = Path("/mnt/d/a_WORK/Projects/PhD/tasks/IMUHOI")
sys.path.insert(0, str(WS / "experiments/21_gppaper_maintable"))
import colab_xfer  # noqa: E402

vm, remote_path = sys.argv[1], sys.argv[2]
base_url, token = colab_xfer._get_fresh_creds(vm)
sess = colab_xfer._http_session()
url = colab_xfer._api_url(base_url, remote_path)
r = sess.get(url, params={"content": "1", "authuser": "0", "colab-runtime-proxy-token": token}, timeout=30)
r.raise_for_status()
data = r.json()
content = data.get("content", "")
if data.get("format") == "base64":
    print(base64.b64decode(content).decode("utf-8", errors="replace"))
else:
    print(content)
