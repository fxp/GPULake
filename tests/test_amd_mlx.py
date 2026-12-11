"""Unit tests for the AMD ROCm and Apple MLX adapters (no GPU required)."""
import asyncio
import sys
import types
from unittest import mock

import pytest

# inventory_extra imports GpuInfo from .inventory, which needs pynvml on import;
# stub it out so these tests run on any machine.
pynvml = types.ModuleType("pynvml")
pynvml.nvmlInit = lambda: None
pynvml.NVMLError = type("NVMLError", (Exception,), {})
sys.modules.setdefault("pynvml", pynvml)

from gpulake.inventory_amd_mlx import MlxInventory, RocmInventory  # noqa: E402
from gpulake.inventory import GpuInfo  # noqa: E402
from gpulake.runners_amd_mlx import MlxRunner, RocmRunner  # noqa: E402


def test_rocm_sysfs_parses_vram_and_gtt(tmp_path, monkeypatch):
    # fake a drm card dir
    dev = tmp_path / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x1002")
    (dev / "mem_info_vram_total").write_text(str(8 << 30))
    (dev / "mem_info_vram_used").write_text(str(1 << 30))
    (dev / "mem_info_gtt_total").write_text(str(56 << 30))
    (dev / "mem_info_gtt_used").write_text(str(2 << 30))
    (dev / "gpu_busy_percent").write_text("7")
    (dev / "pci_bus").write_text("0000:66:00.0")
    real_isdir, real_listdir = __import__("os").path.isdir, __import__("os").listdir
    monkeypatch.setattr("os.path.isdir",
                        lambda p: str(p).startswith(str(tmp_path)) or real_isdir(p))
    monkeypatch.setattr("os.listdir",
                        lambda p: ["card0"] if str(p) == "/sys/class/drm" else real_listdir(p))
    inv = RocmInventory.__new__(RocmInventory)
    inv.tool = "sysfs"
    inv.amd_smi = "amd-smi-missing"
    inv.driver = ""
    inv.log = None
    # amd-smi / rocm-smi are missing: _run returns rc != 0
    gpus = inv._gpus_sysfs(base=str(tmp_path))
    assert len(gpus) == 1
    g = gpus[0]
    assert g.uuid == "AMD-0000:66:00.0"
    # VRAM + GTT both counted (APU budget)
    assert g.mem_total_mib == (64 << 30) // (1 << 20)
    assert g.mem_used_mib == (3 << 30) // (1 << 20)
    assert g.util == 7


def test_mlx_budget_and_used():
    inv = MlxInventory(reserve_fraction=0.5)
    inv.mem_total = 128 << 30
    inv.mem_budget = 64 << 30
    inv._free_fraction = lambda: 0.25  # 25% free -> 75% of budget used
    gpus = inv.gpus()
    assert len(gpus) == 1
    g = gpus[0]
    assert g.uuid == "MLX-0"
    assert g.mem_total_mib == 64 << 30 // (1 << 20) if False else abs(g.mem_total_mib - (64 << 30) // (1 << 20)) <= 1
    assert g.mem_used_mib > 0


@pytest.mark.asyncio
async def test_rocm_gpu_args_swap():
    r = RocmRunner.__new__(RocmRunner)
    r.cfg = {"hsa_gfx": "11.5.1"}
    r.render_node = "/dev/dri/renderD128"
    r.rocm_mounts = ["/opt/sdk"]
    r._gpu_index_by_uuid = {"AMD-gpu0": 0}
    args = r._gpu_args(["AMD-gpu0"])
    assert "--device" in args and "/dev/kfd" in args
    assert "HIP_VISIBLE_DEVICES=0" in args
    assert "ROCR_VISIBLE_DEVICES=0" in args
    assert "HSA_OVERRIDE_GFX_VERSION=11.5.1" in args
    assert "-v" in args and "/opt/sdk:/opt/sdk:ro" in args
    assert "--gpus" not in args


@pytest.mark.asyncio
async def test_mlx_runner_runs_native_process(tmp_path):
    codes = {}
    r = MlxRunner({"stop_timeout": 5, "work_root": str(tmp_path / "jobs")},
                  str(tmp_path / "logs"), lambda jid, code, error: codes.update({jid: (code, error)}))
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.py").write_text("print('mlx-ok')")
    from gpulake.runner import Sandbox
    sb = Sandbox(id="s", name="s", image="native", workdir=str(ws), user="", env=[])
    name = await r.start(9, 1, ["MLX-0"], sb, [sys.executable, "hello.py"], str(ws), {}, "")
    for _ in range(40):
        await asyncio.sleep(0.25)
        if 9 in codes:
            break
    code, error = codes[9]
    assert code == 0, error
    assert "mlx-ok" in open(r.log_path(9)).read()
