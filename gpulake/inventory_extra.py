"""GPU inventories beyond NVIDIA: AMD ROCm and Apple MLX (unified memory).

Each inventory yields the same `GpuInfo` records the coordinator already
understands, so scheduling / policy / store need no changes:

  RocmInventory   AMD GPUs through `amd-smi` (ROCm 6+) or `rocm-smi`, with a
                  sysfs fallback. GPU identity is the PCI dbdf; the effective
                  memory budget is VRAM + GTT (APUs expose their unified memory
                  through GTT).
  MlxInventory    Apple Silicon through `system_profiler` + `sysctl`. There is
                  no separate VRAM: the budget is a share of unified memory,
                  and "processes using the GPU" cannot be listed, so foreign
                  detection is budget-based (a configurable reserve).

`local_inventory(backend)` picks one; "cuda" keeps the NVML path unchanged.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

from .inventory import GpuInfo


def _run(cmd: list[str], timeout: float = 15) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", str(e)


class RocmInventory:
    """AMD GPUs. Prefer `amd-smi`; fall back to `rocm-smi`, then raw sysfs."""

    def __init__(self, log=None, amd_smi_path: str | None = None):
        self.log = log
        self.backend = "rocm"
        self.amd_smi = amd_smi_path or "amd-smi"
        self.driver = ""
        rc, out, _ = _run([self.amd_smi, "version"])
        if rc == 0:
            m = re.search(r"ROCm\s+v?(\d+\.\d+)", out)
            self.driver = m.group(1) if m else ""
            self.tool = "amd-smi"
        else:
            rc, out, _ = _run(["rocm-smi", "--version"])
            if rc == 0:
                m = re.search(r"(\d+\.\d+)", out)
                self.driver = m.group(1) if m else ""
                self.tool = "rocm-smi"
            else:
                self.tool = "sysfs"
        if self.log:
            self.log.info("rocm inventory: tool=%s driver=%s amd_smi=%s", self.tool, self.driver, self.amd_smi)

    # ---- static
    def _gpus_sysfs(self) -> list[GpuInfo]:
        out = []
        base = "/sys/class/drm"
        if not os.path.isdir(base):
            return out
        idx = 0
        for card in sorted(os.listdir(base)):
            if not re.fullmatch(r"card\d+", card):
                continue
            dev = f"{base}/{card}/device"
            if not os.path.isdir(dev):
                continue
            vendor = ""
            try:
                with open(f"{dev}/vendor") as f:
                    vendor = f.read().strip()
            except OSError:
                pass
            if vendor != "0x1002":  # AMD
                continue
            def rd(name, default=0):
                try:
                    with open(f"{dev}/{name}") as f:
                        return int(f.read().strip())
                except (OSError, ValueError):
                    return default
            vram = rd("mem_info_vram_total")
            vram_used = rd("mem_info_vram_used")
            gtt = rd("mem_info_gtt_total")
            gtt_used = rd("mem_info_gtt_used")
            # APUs (Strix Halo): the useful budget is VRAM + GTT; what a process
            # allocates may land in either, so count both as "used".
            total = vram + gtt
            used = vram_used + gtt_used
            try:
                with open(f"{dev}/unique_id") as f:
                    uid = f.read().strip()
            except OSError:
                uid = ""
            try:
                with open(f"{dev}/pci_bus") as f:
                    dbdf = f.read().strip()
            except OSError:
                dbdf = ""
            uuid = uid or f"AMD-{dbdf or card}"
            # product name from lspci (device id -> name); cheap and always present
            name = f"AMD {card}"
            try:
                with open(f"{dev}/device") as f:
                    devid = f.read().strip().lstrip("0").lstrip("x") or "0"
                rc, out_l, _ = _run(["lspci", "-d", f"1002:{devid}", "-nn"], timeout=10)
                if rc == 0 and out_l.strip():
                    line = out_l.strip().splitlines()[0]
                    # drop the slot/class prefix and the trailing bracketed ids
                    m = re.search(r"^[0-9a-f:.]+\s+\S+.*?:\s*(.+?)\s*\[1002:[0-9a-f]+\]", line)
                    if m:
                        name = m.group(1)
                    name = re.sub(r"^Advanced Micro Devices, Inc\. \[AMD/ATI\]\s*", "", name)
                    name = re.sub(r"\s*\[[^\]]*Graphics[^\]]*\]\s*$", "", name)
            except Exception:
                pass
            out.append(GpuInfo(uuid, idx, name, used // (1 << 20), total // (1 << 20),
                               rd("gpu_busy_percent"), [], [], "", 0, 0, 0))
            idx += 1
        return out

    def gpus(self) -> list[GpuInfo]:
        """amd-smi first, rocm-smi next, sysfs last; then per-GPU procs/util refresh."""
        gpus = self._gpus_amdsmi()
        if not gpus:
            gpus = self._gpus_rocmsmi()
        if not gpus:
            gpus = self._gpus_sysfs()
        for g in gpus:
            self._attach_procs(g)
        return gpus

    def _gpus_amdsmi(self) -> list[GpuInfo]:
        rc, out, _ = _run([self.amd_smi, "static", "--json"], timeout=20)
        if rc != 0 or not out.strip():
            return []
        try:
            data = json.loads(out)
        except ValueError:
            return []
        nodes = data if isinstance(data, list) else data.get("gpu_data") or []
        gpus = []
        for i, g in enumerate(nodes):
            asic = g.get("asic") or {}
            vb = (g.get("vram") or {}).get("total") or 0
            if isinstance(vb, str):
                vb = int(re.sub(r"\D", "", vb) or 0)
            ident = (asic.get("asic_serial") or asic.get("partition_id")
                     or f"AMD-{asic.get('device_id', i)}")
            if ident == "N/A":
                ident = f"AMD-gpu{i}"
            name = asic.get("market_name") or asic.get("vendor_name") or "AMD GPU"
            gfx = asic.get("target_graphics_version") or ""
            gpus.append(GpuInfo(str(ident), i, f"{name} ({gfx})" if gfx else name,
                                0, int(vb) // (1 << 20), 0, [], [], "", 0, 0, 0))
        # amd-smi static may not report APU VRAM; fill totals from sysfs
        if gpus and (not gpus[0].mem_total_mib):
            sysfs = self._gpus_sysfs()
            for g in gpus:
                for s in sysfs:
                    if s.index == g.index and s.mem_total_mib:
                        g.mem_total_mib = s.mem_total_mib
        return gpus

    def _gpus_rocmsmi(self) -> list[GpuInfo]:
        rc, out, _ = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showuse", "--json"],
                          timeout=20)
        if rc != 0 or not out.strip():
            return []
        try:
            data = json.loads(out)
        except ValueError:
            return []
        cardmap = {}
        for k, v in (data.get("card") or {}).items():
            cardmap[k] = v
        gpus = []
        cards = sorted({k.split("-")[-1] for k in cardmap}, key=lambda s: (len(s), s))
        for i, card in enumerate(cards):
            v = cardmap.get(f"card-{card}", {})
            name = v.get("Product Name") or "AMD GPU"
            vram = int(re.sub(r"\D", "", str(v.get("vram total", "0")) or "0") or 0)
            gpus.append(GpuInfo(f"AMD-card{card}", i, name, 0, vram // (1 << 20), 0, [], [], "", 0, 0, 0))
        return gpus

    def _attach_procs(self, g: GpuInfo):
        """Refresh mem used / util / pids for one GPU (static fields stay)."""
        if self.tool == "amd-smi":
            rc, out, _ = _run([self.amd_smi, "monitor", "--json"], timeout=10)
            if rc == 0 and out.strip():
                try:
                    data = json.loads(out)
                    nodes = data if isinstance(data, list) else data.get("gpu_data") or []
                    for n in nodes:
                        if int(n.get("gpu", -1)) != g.index:
                            continue
                        u = n.get("vram_used") or {}
                        try:
                            g.mem_used_mib = int(float(u.get("value", 0)) * (1 << 10))  # GB -> MiB
                        except (TypeError, ValueError):
                            pass
                        try:
                            g.util = int(float(n.get("gfx", 0) or 0))
                        except (TypeError, ValueError):
                            g.util = 0
                        break
                except ValueError:
                    pass
        # sysfs refresh (works for util and memory on every ROCm stack)
        for card in (f"/sys/class/drm/{g.index}/device",):
            pass
        # find the sysfs dir by uuid prefix match
        base = "/sys/class/drm"
        try:
            for card in sorted(os.listdir(base)):
                if not re.fullmatch(r"card\d+", card):
                    continue
                dev = f"{base}/{card}/device"
                try:
                    with open(f"{dev}/unique_id") as f:
                        uid = f.read().strip()
                except OSError:
                    uid = ""
                try:
                    with open(f"{dev}/pci_bus") as f:
                        dbdf = f.read().strip()
                except OSError:
                    dbdf = ""
                if g.uuid in (uid, f"AMD-{dbdf or card}"):
                    def rd(name, default=0):
                        try:
                            with open(f"{dev}/{name}") as f:
                                return int(f.read().strip())
                        except (OSError, ValueError):
                            return default
                    used = rd("mem_info_vram_used") + rd("mem_info_gtt_used")
                    if used:
                        g.mem_used_mib = used // (1 << 20)
                    g.util = rd("gpu_busy_percent")
                break
        except OSError:
            pass


class MlxInventory:
    """Apple Silicon. One "GPU" per host backed by unified memory."""

    def __init__(self, log=None, reserve_fraction: float = 0.35):
        self.log = log
        self.backend = "mlx"
        self.reserve_fraction = reserve_fraction
        rc, chip, _ = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        self.chip = chip.strip() or "Apple Silicon"
        rc, mem, _ = _run(["sysctl", "-n", "hw.memsize"])
        self.mem_total = int(mem.strip()) if rc == 0 else 0
        # budget: the share of unified memory the pool may hand out
        self.mem_budget = int(self.mem_total * (1.0 - self.reserve_fraction))
        self.driver = f"mlx ({self.chip})"

    def gpus(self) -> list[GpuInfo]:
        # one device; "used" is what is left of the budget after wired+compressed+app memory
        free_pct = self._free_fraction()
        used = int(self.mem_budget * (1.0 - free_pct))
        total_mib = self.mem_budget // (1 << 20)
        used_mib = used // (1 << 20)
        g = GpuInfo("MLX-0", 0, f"{self.chip} (unified memory)", used_mib, total_mib, 0, [], [], "mlx", 0, 0, 0)
        return [g]

    def _free_fraction(self) -> float:
        try:
            out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r"free percentage:\s*(\d+)%", out)
            if m:
                return max(0.0, min(1.0, int(m.group(1)) / 100.0))
        except Exception:
            pass
        try:
            with open("/usr/bin/true"):
                pass
        except OSError:
            pass
        return 0.3  # conservative default when memory_pressure is unavailable
