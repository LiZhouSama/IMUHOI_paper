#!/home/l/.local/share/uv/tools/google-colab-cli/bin/python
import subprocess
import sys

vm = sys.argv[1]
jid = sys.argv[2]
code = (
    f"import os\n"
    f"lp = '/content/IMUHOI_c22/outputs/IMUHOI++/RNN_cano/gppaper_remaining_20261204/queue/logs/{jid}.log'\n"
    f"if os.path.isfile(lp):\n"
    f"    print('SIZE=', os.path.getsize(lp))\n"
    f"    with open(lp, 'rb') as fh:\n"
    f"        fh.seek(max(0, os.path.getsize(lp) - 1200))\n"
    f"        print(fh.read().decode('utf-8', errors='ignore'))\n"
    f"else:\n"
    f"    print('MISSING', lp)\n"
)
r = subprocess.run(["/home/l/.local/bin/colab", "exec", "-s", vm], input=code, text=True, capture_output=True)
print(r.stdout)
if r.stderr:
    print(r.stderr)
