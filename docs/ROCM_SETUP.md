# ROCm 6.2+ setup for rocm-bench-toolkit

This guide is the shortest path from a fresh Ubuntu 22.04 / 24.04 box with an
AMD GPU to a working `rocm-bench benchmark` run. Other distros work; see the
[official AMD ROCm install guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
for the full matrix.

## 1. Verify the GPU is visible to the kernel

```bash
lspci | grep -iE "vga|display|3d"
# Expected (example):
# 03:00.0 Display controller: AMD ATI Radeon RX 7900 XTX
```

If `lspci` doesn't show the card, the rest won't work — fix that first
(reseat the card, check the PSU, update the BIOS).

## 2. Install ROCm 6.2+

```bash
# Add the AMD ROCm repo (Ubuntu 22.04 example).
sudo apt update
sudo apt install -y wget gnupg
wget https://repo.radeon.com/amdgpu-install/6.2/ubuntu/jammy/amdgpu-install_6.2.60200-1_all.deb
sudo apt install -y ./amdgpu-install_6.2.60200-1_all.deb
sudo amdgpu-install --usecase=rocm,hiplibsdk --no-dkms
sudo usermod -aG render,video $USER
# Log out + back in (or reboot) so the group change takes effect.
```

Verify:

```bash
rocm-smi
# Should print a table with your GPU(s) and their temps/utilisation.

/opt/rocm/bin/rocminfo | head -20
# Should list "Agent 1 / 2" entries for CPU + each GPU.
```

## 3. Install PyTorch for ROCm

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.hip)"
# Expected:
# 2.4.0+rocm6.2 True 6.2.41133-...
```

> ⚠️ On ROCm builds, `torch.cuda.is_available()` is `True` and
> `torch.cuda.get_device_name(0)` returns your AMD GPU. HIP impersonates the
> CUDA Python API on purpose — `rocm-bench-toolkit` handles this for you.

## 4. Install rocm-bench-toolkit

```bash
pip install rocm-bench-toolkit
# or, from source:
pip install -e ".[torch]"
```

Run the smoke test:

```bash
rocm-bench detect
rocm-bench benchmark --preset tinyllama --iterations 3 --max-new-tokens 16
```

If `rocm-bench detect` shows `Backend: rocm` and a real model name, you're
done. If it shows `Backend: cpu` instead, the most common causes are:

1. **You installed the CPU torch wheel.** Re-run step 3 with the ROCm index URL.
2. **Your user is not in the `render`/`video` group.** Re-check step 2.
3. **`rocm-smi` works as root but not as your user.** Check `ls -l /dev/kfd /dev/dri/*`
   — they should be group-readable by `render` / `video`.

## 5. Gotchas worth knowing

- **`HSA_OVERRIDE_GFX_VERSION`** — Some unsupported consumer cards (e.g.
  RX 6700 XT, gfx1031) need `export HSA_OVERRIDE_GFX_VERSION=10.3.0` before
  PyTorch will run. Officially-supported Instinct / 7900-series cards do not.
- **Container option.** AMD ships official ROCm + PyTorch images:
  `docker run --device=/dev/kfd --device=/dev/dri --group-add video --rm -it rocm/pytorch:latest`
- **MI300X / data-center cards** usually ship pre-flashed with the right vBIOS;
  no `HSA_OVERRIDE` is needed.
- **flash-attn on ROCm** is supported via the [Composable Kernel](https://github.com/ROCm/composable_kernel)
  build, but it is **not** required by `rocm-bench-toolkit`'s default presets.

## 6. Next steps

- Run `rocm-bench benchmark --preset llama-3-8b` once you've accepted the HF
  gated-access agreement for Llama 3.
- Open an issue with your `rocm-bench report` Markdown output — we're building
  a community results table.
