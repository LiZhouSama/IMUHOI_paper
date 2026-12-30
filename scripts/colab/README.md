# Google Colab Remote Training & Evaluation Bridge

Persistent WSL-to-Colab toolkit migrated from Claude session `86a1e359` ("Google Colab 网络训练连接") so Antigravity and CLI scripts can allocate, SSH/rsync into, run jobs on, and safely release Google Colab VMs without relying on `/tmp` scratch files.

## 1. Quick Usage (from WSL)

```bash
source scripts/colab/colab_env.sh

# Check CU balance and active VMs (0 CU cost)
colab usage < /dev/null
colab sessions < /dev/null

# Allocate a GPU VM (L4: 2.33 CU/h | A100: 8.16 CU/h | G4 RTX PRO 6000: 11.2 CU/h)
bash scripts/colab/try_new.sh work1 L4 10

# Execute Python in persistent Jupyter kernel (/content)
echo 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))' | colab exec -s work1

# Run shell commands or rsync over guarded SSH (wildcard `colab-<name>`, never auto-spawns dead VMs)
ssh -F scripts/colab/ssh_config colab-work1 'nvidia-smi' < /dev/null
rsync -az -e "ssh -F scripts/colab/ssh_config" scripts/colab/pydeps/ colab-work1:/content/pydeps/

# Always release VM when finished
colab stop -s work1 < /dev/null
```

## 2. Operational Constraints & Lessons Verified in `86a1e359`

1. **Proxy in non-interactive shells**: `colab` CLI requires `HTTPS_PROXY=http://<wsl_host_ip>:7897`. `scripts/colab/colab_env.sh` auto-detects the current WSL default gateway IP. Transient `SSLEOFError` during OAuth refresh only needs a retry (stored keyring token in `~/.local/share/python_keyring/keyring_pass.cfg` remains valid).
2. **Guarded SSH (`colab_proxy.sh`)**: Bare `colab ssh --proxy-mode -s <name>` silently allocates a **new billed VM** if `<name>` was reclaimed or stopped. Always route SSH/rsync through `scripts/colab/ssh_config`, which verifies `[<name>]` is present in `colab sessions` first.
3. **Single concurrent SSH per VM (`HTTP 429`)**: Colab allows one SSH tunnel at a time per runtime with a brief release delay; space back-to-back `ssh`/`rsync` calls by a few seconds or retry on exit 255/429.
4. **Concurrency & Stock Limits**:
   - Observed per-GPU-type cap: **2 concurrent runtimes per GPU type** (`HTTP 412` on a 3rd L4), keep `<= 3` total GPU runtimes active simultaneously and touch via SSH every ~8 min (`keepalive`) to prevent idle eviction (~40–60 min).
   - `HTTP 503` indicates out-of-stock (`G4` = 48-vCPU EPYC + RTX PRO 6000 96 GB is ~1.7× faster per job than local 4080S when available; `A100` 40 GB and `L4` 23 GB are standard workhorses; avoid `T4` due to 2 vCPUs and no bf16).
5. **Colab Python 3.13 / NumPy 2.4 Compatibility**:
   - Upload `scripts/colab/pydeps` (`pytorch3d` rotation subset + `human_body_prior`, 1.2 MB) and run with `PYTHONPATH=/content/pydeps TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`.
   - Checkpoints saved on Colab (`numpy 2.4`) pickle `rng_state` under `numpy._core.*`. Before `torch.load` in the local WSL `SAGE` env (`numpy 1.23.5`), either convert with `convert_np2_ckpt.py` or alias `sys.modules.setdefault("numpy._core", numpy.core)`.
