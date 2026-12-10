"""Configuration: defaults deep-merged with a YAML file."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "server": {
        # Addresses the REST + MCP API binds to. Sandboxes reach the host through the
        # docker0 gateway IP (works from any user-defined bridge network too).
        "listen": ["127.0.0.1:7070", "10.100.0.1:7070"],
        # URL handed to sandboxes (GPULAKE_URL).
        "public_url": "http://10.100.0.1:7070",
        # Host-only admin API (gpuctl). File permissions are the auth.
        "admin_socket": "~/.gpulake/admin.sock",
        "db": "~/.gpulake/gpulake.db",
        "log_dir": "~/.gpulake/logs",
        # This host's GPUs: backend "cuda" (default) uses NVML; "rocm" uses
        # amd-smi/rocm-smi/sysfs; "mlx" is Apple Silicon unified memory.
        "backend": "cuda",
        # Only for backend "cuda": "auto" uses the GPUs if there are any; false for
        # a laptop or CPU server that only schedules rented GPUs (`backends:`);
        # true to refuse to start without them.
        "local_gpus": "auto",
        "tick": "2s",
        "sample_every": "5s",   # pool GPU utilization samples for `gpuctl report` (0 = off)
        "sample_keep": "3d",
        # Name of this coordinator; job containers are "<instance>-j<N>" with label gpulake.instance.
        # Give each coordinator on the same Docker host a different one.
        "instance": "gpulake",
    },
    "pool": {
        # GPUs managed by the coordinator (indices or UUIDs). Only used to seed the pool
        # the first time; afterwards `gpuctl pool add/remove` is the source of truth.
        "initial": [],
        # A pool GPU that is not leased but has processes / memory in use is "foreign"
        # (someone outside the coordinator is using it). It must stay clean this long
        # before it is handed out again.
        "settle": "120s",
        "busy_mem_mib": 1024,
        "hidden_grace": "10s",  # GPU memory in use with no process visible must last this long to count
        # false: hand out pool GPUs even while processes outside the coordinator use them
        # (dev boxes / tests whose jobs need no GPU memory). Keep true in production.
        "respect_foreign": True,
    },
    "runner": {
        "shm_size": "32g",
        "stop_timeout": 30,  # seconds between SIGTERM and SIGKILL
        # A foreground `gpurun` job whose client disconnects is stopped after this long
        # (unless a client re-attaches).
        "attach_grace": "15s",
        # Default lead time for the opt-in pre-expiry signal (`gpurun --notify-signal USR1`).
        "notify_before": "5m",
        "extra_args": [],  # extra `docker run` flags for job containers
        # Default for jobs that don't choose: start each job from a snapshot (`docker commit`) of the
        # sandbox, so it sees changes outside the shared volumes (patched libraries, pip installs).
        # Per job: `gpurun --snapshot/--no-snapshot`, gpu_run(snapshot=...).
        "snapshot": False,
        "snapshot_timeout": 1200,  # seconds allowed for one snapshot commit
        "start_timeout": 120,  # seconds allowed for one job's `docker run -d` (raise it on a slow Docker daemon)
        # a submitted job whose machine was lost (preempted, unreachable, gone) is rerun on other GPUs this many
        # times; its view says so (attempts, retry_reason). 0: it ends as `lost`.
        "retry_lost": 2,
    },
    "policy": {
        "idle_reclaim": "15m",
        # ... and this soon while a queued request could use the lease's GPUs (others are waiting): measured
        # with real agents, held leases sat idle 57% of the time while other agents queued up to 73 min
        "idle_reclaim_contended": "5m",
        # A grant made while the request was queued must be claimed (the agent is told about it by any
        # call) within this long, or it goes back to the end of the queue; a second miss cancels it.
        # The lease clock and charging start at the claim. 0 disables (clock starts at the grant).
        "claim_deadline": "5m",
        "expiry_warning": "10m",
        "expiry_grace": "2m",
        "min_hours": 0.05,
        # Per-agent limits ("user/agent"); budgets are GPU-hours in a rolling window.
        "defaults": {
            "max_gpus_per_lease": 2,
            "max_hours_per_lease": 2,
            "max_concurrent_gpus": 2,
            "max_pending_requests": 1,
            "max_extensions": 2,
            "priority": 0,
            "budgets": [{"gpu_hours": 2, "window": "8h"}],
        },
        # fnmatch patterns on "user/agent", applied in order over the defaults.
        "agents": {},
        # Per-user limits (summed over all of a user's agents). "default" applies to all.
        "users": {
            "default": {"max_concurrent_gpus": 8, "budgets": [{"gpu_hours": 8, "window": "8h"}]},
        },
    },
}

_DUR = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([smhd]?)\s*$")
_MULT = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(v) -> float:
    """'90s' / '15m' / '8h' / '7d' / number-of-seconds -> seconds."""
    if isinstance(v, (int, float)):
        return float(v)
    m = _DUR.match(str(v))
    if not m:
        raise ValueError(f"bad duration: {v!r}")
    return float(m.group(1)) * _MULT[m.group(2)]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None) -> dict:
    user = {}
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user)
    # agents/users maps replace rather than merge with defaults' examples
    if "policy" in user and "users" in user["policy"]:
        cfg["policy"]["users"] = copy.deepcopy(user["policy"]["users"])
    for k in ("admin_socket", "db", "log_dir"):
        cfg["server"][k] = os.path.expanduser(cfg["server"][k])
    cfg["_path"] = path
    return cfg


def ensure_dirs(cfg: dict) -> None:
    for p in (cfg["server"]["db"], cfg["server"]["admin_socket"]):
        Path(p).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    Path(cfg["server"]["log_dir"]).mkdir(parents=True, exist_ok=True, mode=0o700)
