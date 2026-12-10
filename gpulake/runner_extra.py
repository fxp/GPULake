"""Job runners beyond NVIDIA: AMD ROCm (Docker with /dev/kfd) and Apple MLX
(native processes).

RocmRunner  subclasses the existing DockerRunner; only the GPU-arguments differ
            (no `--gpus`, instead /dev/kfd + /dev/dri + HIP/ROCR visible-device
            env vars). Sandboxes, snapshots, volumes-from and network-sharing
            all keep working.

MlxRunner   macOS has no GPU passthrough into containers, so a job is a *native
            process* started in its own process group (setsid) in the sandbox's
            working directory. Attribution is by pgid; snapshots are zips of the
            workspace instead of docker commits. Isolation is coarser: a job
            runs as the coordinator's user with a memory budget, not in a
            container.
"""
from __future__ import annotations

import asyncio
import os
import signal
import time
from dataclasses import replace

from .runner import (DockerRunner, RunnerError, GpuFault, MachineUnavailable,
                     GPU_START_ERRORS, JOB_PREFIX)

ROCM_GPU_START_ERRORS = GPU_START_ERRORS + (
    "amdgpu", "kfd", "rocm", "hip", "hsa", "invalid device", "out of memory",
)
MLX_GPU_START_ERRORS = GPU_START_ERRORS + ("metal", "mps", "mlx")


class RocmRunner(DockerRunner):
    """DockerRunner whose job containers see the host's AMD GPUs.

    The kfd device plus one render node expose all AMD GPUs to the container;
    per-GPU selection happens through HIP/ROCR visible-device env vars (indices).
    """

    def __init__(self, *a, render_node: str = "/dev/dri/renderD128", rocm_mounts: list[str] = (), **kw):
        super().__init__(*a, **kw)
        self.render_node = render_node
        self.rocm_mounts = [m for m in (rocm_mounts or ()) if m]
        self._gpu_index_by_uuid: dict[str, int] = {}

    def set_inventory(self, inv):
        """The backends layer hands us the inventory so start() can map uuid -> index."""
        self._gpu_index_by_uuid = {g.uuid: g.index for g in inv.gpus()}

    def _gpu_args(self, gpu_uuids: list[str]) -> list[str]:
        indices = ",".join(
            str(self._gpu_index_by_uuid.get(u, i))
            for i, u in enumerate(gpu_uuids)
        )
        args = ["--device", "/dev/kfd"]
        if os.path.exists(self.render_node):
            args += ["--device", self.render_node]
        args += ["--group-add", "video",
                 "-e", f"HIP_VISIBLE_DEVICES={indices}",
                 "-e", f"ROCR_VISIBLE_DEVICES={indices}"]
        if self.cfg.get("hsa_gfx"):
            args += ["-e", f"HSA_OVERRIDE_GFX_VERSION={self.cfg['hsa_gfx']}"]
        for m in self.rocm_mounts:  # host ROCm SDK dirs, mounted read-only
            args += ["-v", f"{m}:{m}:ro"]
        for m in self.cfg.get("extra_ro_mounts") or []:  # e.g. the uv python + venv
            args += ["-v", f"{m}:{m}:ro"]
        return args

    # --- DockerRunner.start() calls the module-level `sh(...)` for every docker
    # command, including the `docker run` with `--gpus device=<uuids>`. We swap
    # the module's `sh` for the duration of one start() so those two tokens are
    # replaced by our AMD device args; everything else (watch, reattach, rm)
    # keeps working unchanged.
    async def start(self, job_id: int, lease_id: int, gpu_uuids: list[str], sb,
                    argv: list[str], cwd: str, env: dict[str, str], user: str,
                    snapshot: bool = False, pretaken: bool = False) -> str:
        from . import runner as runner_mod
        self._pending_gpu_args = self._gpu_args(gpu_uuids)
        # The job must run on a ROCm-capable image (the sandbox's image may not
        # have the ROCm userspace). Mount the host's ROCm SDK dirs read-only so
        # host-built venvs work inside the job.
        want_rocm_image = self.cfg.get("default_image")
        if want_rocm_image:
            import logging
            logging.getLogger("gpulake.runner").info(
                "J%d: using ROCm base image %s instead of sandbox image %s",
                job_id, want_rocm_image, sb.image[:60])
            sb = replace(sb, image=want_rocm_image)
        orig_sh = runner_mod.sh

        async def amd_sh(*args, timeout=60):
            out, skip = [], False
            for a in args:
                if skip:
                    skip = False
                    continue
                if a == "--gpus":
                    out.extend(self._pending_gpu_args)
                    skip = True  # the next token is the device=<...> value
                    continue
                out.append(a)
            return await orig_sh(*out, timeout=timeout)

        runner_mod.sh = amd_sh
        try:
            import logging
            logging.getLogger("gpulake.runner").info(
                "rocm start J%d: gpu_args=%s", job_id, self._pending_gpu_args)
            return await super().start(job_id, lease_id, gpu_uuids, sb, argv, cwd, env, user,
                                       snapshot=snapshot, pretaken=pretaken)
        finally:
            runner_mod.sh = orig_sh


class NativeRunner:
    """Common base for runners that start host processes instead of containers."""

    def __init__(self, rcfg: dict, log_dir: str, on_exit, instance: str = "gpulake"):
        self.instance = instance
        self.cfg = rcfg
        self.log_dir = log_dir
        self.on_exit = on_exit
        self.stop_timeout = int(rcfg.get("stop_timeout", 30))
        self.attach_grace = int(rcfg.get("attach_grace_s", 15))
        self.launch_s: dict[int, float] = {}
        self._tasks: dict[int, asyncio.Task] = {}
        self._procs: dict[int, asyncio.subprocess.Process] = {}
        self._pgids: dict[int, int] = {}

    # -- inventory hook (set by backends.build)
    def _inventory_gpus(self):
        return getattr(self, "_inv", [])

    # -- shared: log helpers
    def log_path(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.log")

    def following(self, job_id: int) -> bool:
        return job_id in self._tasks

    def boot_wait(self, job_id: int) -> float:
        return self.launch_s.pop(job_id, 0.0)

    def prune_logs(self, max_age_s: float = 7 * 86400):
        now = time.time()
        try:
            for f in os.listdir(self.log_dir):
                p = os.path.join(self.log_dir, f)
                if now - os.path.getmtime(p) > max_age_s:
                    os.unlink(p)
        except OSError:
            pass

    async def exists_in(self, sb, cwd, paths):
        """Native runner: the sandbox's workspace is a host directory; check it directly."""
        out = []
        for path in paths:
            full = os.path.join(cwd, path) if not os.path.isabs(path) else path
            if not os.path.exists(full):
                out.append(path)
        return out

    async def _wait(self, job_id: int, name: str):
        code, error = None, None
        try:
            proc = self._procs.get(job_id)
            if proc is None:
                error = "process vanished"
            else:
                code = await proc.wait()
        except Exception as e:  # pragma: no cover
            log_error(f"job {job_id} watcher failed: {e}")
            error = str(e)
        finally:
            self._procs.pop(job_id, None)
            self._pgids.pop(job_id, None)
            self._tasks.pop(job_id, None)
            self.on_exit(job_id, code, error)


def log_error(msg: str):
    import logging
    logging.getLogger("gpulake.runner").error("%s", msg)


class MlxRunner(NativeRunner):
    """Jobs are native processes on the macOS host, each in its own process group."""

    def __init__(self, rcfg: dict, log_dir: str, on_exit, instance: str = "gpulake",
                 work_root: str = "~/.gpulake/mlx-jobs"):
        super().__init__(rcfg, log_dir, on_exit, instance)
        self.work_root = os.path.expanduser(rcfg.get("work_root", work_root))
        os.makedirs(self.work_root, exist_ok=True)

    # -- snapshots: zip the sandbox's workspace instead of a docker commit
    def snapshot_path(self, job_id: int) -> str:
        return os.path.join(self.log_dir, f"j{job_id}.snapshot.tar.gz")

    async def presnapshot(self, job_id: int, sb, cwd: str | None = None):
        cwd = cwd or sb.workdir
        t0 = time.monotonic()
        rc, _, err = await _sh_tar(cwd, self.snapshot_path(job_id))
        if rc != 0:
            raise RunnerError("snapshot of the workspace failed: " + err)
        self.launch_s[job_id] = 0.0
        if not hasattr(self, "snapshot_s"):
            self.snapshot_s: dict[int, float] = {}
        self.snapshot_s[job_id] = time.monotonic() - t0

    async def drop_snapshot(self, job_id: int):
        try:
            os.unlink(self.snapshot_path(job_id))
        except OSError:
            pass
        if hasattr(self, "snapshot_s"):
            self.snapshot_s.pop(job_id, None)

    async def prune_snapshots(self, keep=()):
        try:
            for f in os.listdir(self.log_dir):
                if not f.endswith(".snapshot.tar.gz"):
                    continue
                tag = f.split(".")[0].lstrip("j")
                if tag.isdigit() and int(tag) not in self._tasks and int(tag) not in keep:
                    os.unlink(os.path.join(self.log_dir, f))
        except OSError:
            pass

    async def start(self, job_id: int, lease_id: int, gpu_uuids: list[str], sb,
                    argv: list[str], cwd: str, env: dict[str, str], user: str,
                    snapshot: bool = False, pretaken: bool = False) -> str:
        name = f"{self.instance}-mlx-j{job_id}"
        workdir = os.path.join(self.work_root, f"j{job_id}")
        os.makedirs(workdir, exist_ok=True)
        # unpack a submit-time snapshot if we have one, so the job sees the code as submitted
        snap = self.snapshot_path(job_id)
        if snapshot and os.path.exists(snap):
            await _untar(snap, workdir)
        # resolve the sandbox workspace to its host path (ml job cwd): use cwd directly if it exists
        run_cwd = cwd if os.path.isdir(cwd) else workdir
        envf = dict(env)
        envf.setdefault("GPUMESH_BACKEND", "mlx")
        envf.pop("CUDA_VISIBLE_DEVICES", None)
        log = open(self.log_path(job_id), "wb")
        t0 = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=run_cwd, env=envf,
                stdout=log, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,  # own process group: attribution + kill
            )
        except OSError as e:
            log.close()
            raise RunnerError(f"cannot start the job: {e}") from e
        self._procs[job_id] = proc
        try:
            os.setpgid(proc.pid, proc.pid)  # no-op if start_new_session already did it
        except (PermissionError, ProcessLookupError):
            pass
        self._pgids[job_id] = proc.pid
        self.launch_s[job_id] = time.monotonic() - t0
        self._tasks[job_id] = asyncio.create_task(self._wait(job_id, name))
        return name

    async def attribute(self, pids):
        """pid -> lease id by process group; everything else is foreign."""
        out = {}
        for pid in pids:
            try:
                pgid = os.getpgid(pid)
            except (ProcessLookupError, PermissionError):
                out[pid] = None
                continue
            lease = None
            for jid, pg in self._pgids.items():
                if pg == pgid:
                    lease = jid
                    break
            out[pid] = lease
        return out

    async def signal(self, name: str, sig: str):
        job_id = self._job_of(name)
        if job_id is None:
            return
        proc = self._procs.get(job_id)
        if proc and proc.returncode is None:
            try:
                os.killpg(proc.pid, getattr(signal, sig, signal.SIGTERM))
            except (ProcessLookupError, PermissionError):
                pass

    async def stop(self, name: str, attempts: int = 3):
        job_id = self._job_of(name)
        if job_id is None:
            return
        proc = self._procs.get(job_id)
        if not proc:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        for _ in range(attempts):
            await asyncio.sleep(1)
            if proc.returncode is not None:
                return
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    async def remove(self, name: str):
        pass

    async def reattach(self, job_id: int, name: str):
        """After a coordinator restart we cannot re-attach to a foreign pgid; the
        process keeps running and the lease's GPU stays held until it exits."""
        pass

    async def list_job_containers(self):
        return {}

    def _job_of(self, name: str) -> int | None:
        suffix = name.rsplit("j", 1)[-1]
        try:
            return int(suffix)
        except ValueError:
            return None


async def _sh_tar(cwd: str, dest: str) -> tuple[int, str]:
    p = await asyncio.create_subprocess_exec(
        "tar", "--exclude=.git", "--exclude=__pycache__", "-czf", dest, ".",
        cwd=cwd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    _, err = await p.communicate()
    return p.returncode, err.decode(errors="replace")


async def _untar(src: str, dest: str):
    p = await asyncio.create_subprocess_exec(
        "tar", "-xzf", src, "-C", dest,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    await p.communicate()
