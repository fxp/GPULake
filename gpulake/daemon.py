"""gpu-coordinatord entry point."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os

from aiohttp import web

from .api import admin_app, agent_app
from .config import ensure_dirs, load_config
from .coordinator import Coordinator
from .store import Store

log = logging.getLogger("gpulake")


async def serve(cfg: dict, inventory=None, runner=None):
    from .inventory import local_inventory
    from .runner import DockerRunner

    ensure_dirs(cfg)
    store = Store(cfg["server"]["db"])
    holder = {}
    on_exit = lambda *a: holder["c"].on_job_exit(*a)  # noqa: E731
    backend = str(cfg["server"].get("backend", "cuda")).lower()
    if inventory is None:
        rcfg = cfg.get("runner") or {}
        amd_smi = rcfg.get("amd_smi")
        if backend == "rocm":
            from .inventory_amd_mlx import RocmInventory
            inventory = RocmInventory(log, amd_smi_path=amd_smi)
        elif backend == "mlx":
            from .inventory_amd_mlx import MlxInventory
            inventory = MlxInventory(log, reserve_fraction=float(rcfg.get("mlx_reserve_fraction", 0.35)))
        else:
            inventory = local_inventory(cfg["server"].get("local_gpus", "auto"), log)
    if runner is None:
        from .backends import build
        if backend == "rocm":
            from .runners_amd_mlx import RocmRunner
            local = RocmRunner(cfg["runner"], cfg["server"]["log_dir"], on_exit=on_exit,
                               instance=cfg["server"]["instance"],
                               render_node=cfg["runner"].get("render_node", "/dev/dri/renderD128"),
                               rocm_mounts=cfg["runner"].get("rocm_mounts") or [])
        elif backend == "mlx":
            from .runners_amd_mlx import MlxRunner
            local = MlxRunner(cfg["runner"], cfg["server"]["log_dir"], on_exit=on_exit,
                              instance=cfg["server"]["instance"])
        else:
            local = DockerRunner(cfg["runner"], cfg["server"]["log_dir"], on_exit=on_exit,
                                 instance=cfg["server"]["instance"])
        runner = build(cfg, inventory, local, on_exit)   # local GPUs + any `backends:` (RunPod, Vast.ai, ...)
        inventory = runner
    coord = Coordinator(cfg, store, inventory, runner)
    holder["c"] = coord

    runners = []
    ar = web.AppRunner(agent_app(coord), access_log=None)
    await ar.setup()
    runners.append(ar)
    bound = 0
    for addr in cfg["server"]["listen"]:
        host, port = addr.rsplit(":", 1)
        try:
            await web.TCPSite(ar, host, int(port)).start()
            bound += 1
            log.info("agent API listening on http://%s", addr)
        except OSError as e:
            log.warning("cannot listen on %s: %s", addr, e)
    if not bound:
        raise SystemExit("could not bind any agent API address")

    sock = cfg["server"]["admin_socket"]
    if len(sock.encode()) > 100:
        raise SystemExit(f"admin_socket path is too long for a unix socket ({len(sock)} > 100 bytes): {sock}")
    if os.path.exists(sock):
        os.unlink(sock)
    adr = web.AppRunner(admin_app(coord), access_log=None)
    await adr.setup()
    runners.append(adr)
    old = os.umask(0o177)
    try:
        await web.UnixSite(adr, sock).start()
    finally:
        os.umask(old)
    os.chmod(sock, 0o600)
    log.info("admin API on unix:%s", sock)
    log.info("pool: %s", [(r["idx"], r["state"]) for r in coord.pool()])
    try:
        await coord.run()
    finally:
        for r in runners:
            await r.cleanup()
        if hasattr(runner, "shutdown"):   # rented machines not running a job are given back
            await runner.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu-coordinatord")
    ap.add_argument("-c", "--config", default=os.environ.get("GPULAKE_CONFIG"))
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config)

    async def run():
        # SIGTERM (systemd, a launcher's terminate()) ends the service the way Ctrl-C does, so cleanup runs
        import signal
        task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        try:
            await serve(cfg)
        except asyncio.CancelledError:
            log.info("stopping")
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
