"""Controlled start/release of the remote vl-model service on port 8001.

Safety contract:
- Only listeners on the configured port (default 8001) that belong to the SSH
  login user *and* whose ``/proc/<pid>/cmdline`` contains every configured
  process marker (default: ``llama-server`` + ``vl-model``) are terminated.
- Signals are sent to exact PIDs only: ``TERM``, wait for the grace period,
  then ``KILL`` for still-alive managed PIDs.  ``pkill`` / ``killall`` are
  never generated.
- An unmanaged listener on the port is reported and left untouched.
- A legacy reload script is deliberately not used because its stop path kills by
  process alias instead of exact PID.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests
import yaml

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
DEFAULT_SSH_TARGET = ""                       # set via config or VL_REMOTE_SSH_TARGET
DEFAULT_SSH_KEY = ""                          # set via config or VL_REMOTE_SSH_KEY
DEFAULT_PROFILE = "remote_vl"
DEFAULT_REMOTE_BIN = "/opt/vl-server/bin/llama-server"
DEFAULT_REMOTE_MODEL = "/models/vl-model.gguf"
DEFAULT_REMOTE_MMPROJ = "/models/mmproj-F16.gguf"
DEFAULT_REMOTE_LD_LIBRARY_PATH = ""

FAILURE_CATEGORY_OOM = "CUDA 显存不足 (OOM)"
FAILURE_CATEGORY_PORT = "端口 8001 被占用"
FAILURE_CATEGORY_MISSING = "模型文件/可执行文件不存在"
FAILURE_CATEGORY_SSH = "SSH 连接超时"
FAILURE_CATEGORY_HEALTH_TIMEOUT = "健康检查超时"
FAILURE_CATEGORY_PROCESS_EXITED = "进程提前退出"
FAILURE_CATEGORY_VRAM = "显存不足"
FAILURE_CATEGORY_UNKNOWN = "未知错误"

SshRunner = Callable[[str, float], tuple[int, str, str]]
HttpProbe = Callable[[str, float], tuple[bool, str]]


@dataclass(frozen=True)
class RemoteControlConfig:
    profile: str
    base_url: str
    ssh_target: str
    ssh_key: str
    port: int
    model_alias: str
    required_cmdline_markers: tuple[str, ...]
    connect_timeout_sec: int = 5
    ssh_timeout_sec: float = 15.0
    release_grace_sec: float = 3.0
    release_timeout_sec: float = 15.0
    start_ready_timeout_sec: float = 120.0
    start_ssh_timeout_sec: float = 30.0
    poll_interval_sec: float = 2.0
    management_url: str = ""
    remote_workdir: str = "/opt/vl-server"
    remote_llama_bin: str = DEFAULT_REMOTE_BIN
    remote_model_path: str = DEFAULT_REMOTE_MODEL
    remote_mmproj_path: str = DEFAULT_REMOTE_MMPROJ
    remote_log_path: str = "/tmp/vl_server.log"
    remote_ld_library_path: str = DEFAULT_REMOTE_LD_LIBRARY_PATH
    remote_server_args: str = "-c 32768 -ngl 999"
    min_free_vram_mb: int = 20000
    failure_log_tail_lines: int = 30


@dataclass
class RemoteListener:
    pid: int
    user: str
    cmdline: str


@dataclass
class RemoteInspect:
    ssh_ok: bool
    ssh_user: str = ""
    port_listening: bool = False
    listeners: list[RemoteListener] = field(default_factory=list)
    error: str = ""


@dataclass
class RemoteGpuProcess:
    pid: int
    name: str
    used_mb: int


@dataclass
class RemoteGpu:
    index: int
    name: str
    total_mb: int
    used_mb: int
    free_mb: int


@dataclass
class RemotePreflight:
    ssh_ok: bool
    ssh_user: str = ""
    port_listening: bool = False
    listeners: list[RemoteListener] = field(default_factory=list)
    gpus: list[RemoteGpu] = field(default_factory=list)
    gpu_processes: list[RemoteGpuProcess] = field(default_factory=list)
    gpu_error: str = ""
    log_tail: str = ""
    error: str = ""

    @property
    def max_free_mb(self) -> int | None:
        if not self.gpus:
            return None
        return max(gpu.free_mb for gpu in self.gpus)


@dataclass
class RemoteDiagnostics:
    ssh_ok: bool
    pid_alive: bool | None = None
    port_listening: bool = False
    gpus: list[RemoteGpu] = field(default_factory=list)
    gpu_processes: list[RemoteGpuProcess] = field(default_factory=list)
    log_tail: str = ""
    error: str = ""


@dataclass
class RemoteActionResult:
    action: str
    ok: bool
    status: str
    message: str
    pids: list[int] = field(default_factory=list)
    port_listening: bool | None = None
    online: bool | None = None
    elapsed_sec: float = 0.0
    category: str = ""
    short_message: str = ""
    detail: str = ""
    log_tail: str = ""


def _port_from_url(url: str, default: int = 8001) -> int:
    try:
        parsed = urlparse(url)
        return int(parsed.port or default)
    except (TypeError, ValueError):
        return default


def load_remote_control_config(config_path: Path) -> RemoteControlConfig:
    """Load the ``remote_control`` section plus the linked model profile."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    rc = cfg.get("remote_control") or {}
    profile = str(rc.get("profile") or DEFAULT_PROFILE)
    profile_cfg = (cfg.get("profiles") or {}).get(profile, {})
    base_url = str(rc.get("base_url") or profile_cfg.get("base_url") or "").rstrip("/")
    model_alias = str(rc.get("model_alias") or profile_cfg.get("model") or "vl-model")
    port = int(rc.get("port") or _port_from_url(base_url, 8001))
    if not base_url:
        host = str(rc.get("host") or "127.0.0.1")
        base_url = f"http://{host}:{port}/v1"
    markers = rc.get("required_cmdline_markers") or ["llama-server", model_alias]
    if isinstance(markers, str):
        markers = [markers]
    markers = tuple(str(m) for m in markers if str(m).strip())
    ssh_target = os.environ.get("VL_REMOTE_SSH_TARGET") or str(rc.get("ssh_target") or DEFAULT_SSH_TARGET)
    ssh_key = os.environ.get("VL_REMOTE_SSH_KEY") or str(rc.get("ssh_key") or DEFAULT_SSH_KEY)
    return RemoteControlConfig(
        profile=profile,
        base_url=base_url,
        ssh_target=ssh_target,
        ssh_key=ssh_key,
        port=port,
        model_alias=model_alias,
        required_cmdline_markers=markers,
        connect_timeout_sec=int(rc.get("connect_timeout_sec", 5)),
        ssh_timeout_sec=float(rc.get("ssh_timeout_sec", 15.0)),
        release_grace_sec=float(rc.get("release_grace_sec", 3.0)),
        release_timeout_sec=float(rc.get("release_timeout_sec", 15.0)),
        start_ready_timeout_sec=float(rc.get("start_ready_timeout_sec", 120.0)),
        start_ssh_timeout_sec=float(rc.get("start_ssh_timeout_sec", 30.0)),
        poll_interval_sec=float(rc.get("poll_interval_sec", 2.0)),
        management_url=str(rc.get("management_url") or "").strip(),
        remote_workdir=str(rc.get("remote_workdir") or "/opt/vl-server"),
        remote_llama_bin=str(rc.get("remote_llama_bin") or DEFAULT_REMOTE_BIN),
        remote_model_path=str(rc.get("remote_model_path") or DEFAULT_REMOTE_MODEL),
        remote_mmproj_path=str(rc.get("remote_mmproj_path") or DEFAULT_REMOTE_MMPROJ),
        remote_log_path=str(rc.get("remote_log_path") or "/tmp/vl_server.log"),
        remote_ld_library_path=str(rc.get("remote_ld_library_path") or DEFAULT_REMOTE_LD_LIBRARY_PATH),
        remote_server_args=str(rc.get("remote_server_args") or "-c 32768 -ngl 999"),
        min_free_vram_mb=max(0, int(rc.get("min_free_vram_mb", 20000))),
        failure_log_tail_lines=max(1, int(rc.get("failure_log_tail_lines", 30))),
    )


def run_ssh_command(cfg: RemoteControlConfig, script: str, timeout: float) -> tuple[int, str, str]:
    """Feed a bash script to the remote host over non-interactive SSH."""
    key_path = Path(os.path.expanduser(cfg.ssh_key))
    if not key_path.is_file():
        return 255, "", f"SSH 私钥不存在: {key_path}"
    ssh_bin = shutil.which("ssh") or "ssh"
    command = [
        ssh_bin,
        "-i",
        str(key_path),
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(cfg.connect_timeout_sec)}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        cfg.ssh_target,
        "bash",
        "-s",
    ]
    try:
        proc = subprocess.run(
            command,
            input=script.encode("utf-8"),
            capture_output=True,
            timeout=max(1.0, float(timeout)),
            creationflags=CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return 124, "", "ssh timeout"
    except OSError as exc:
        return 127, "", f"{type(exc).__name__}: {exc}"
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"),
        proc.stderr.decode("utf-8", "replace"),
    )


def _ssh_runner_for(cfg: RemoteControlConfig) -> SshRunner:
    return lambda script, timeout: run_ssh_command(cfg, script, timeout)


def _port_endswith_regex(port: int) -> str:
    return rf"[:.]{int(port)}$"


def build_inspect_script(cfg: RemoteControlConfig) -> str:
    port = int(cfg.port)
    regex = _port_endswith_regex(port)
    return "\n".join(
        [
            "set -u",
            'echo "SSH_USER=$(id -un)"',
            (
                f"if ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {found=1} END {exit !found}'; then "
                "echo PORT_LISTENING=1; else echo PORT_LISTENING=0; fi"
            ),
            (
                f"pids=$(ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {print $0}' | grep -oE 'pid=[0-9]+' | "
                "cut -d= -f2 | sort -u || true)"
            ),
            "for pid in $pids; do",
            '  owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d "[:space:]")',
            '  cmd=$(tr \'\\0\' \' \' < "/proc/$pid/cmdline" 2>/dev/null || true)',
            '  printf "LISTENER=%s\\t%s\\t%s\\n" "$pid" "${owner:-unknown}" "$cmd"',
            "done",
            "",
        ]
    )


def _gpu_query_lines() -> list[str]:
    """Shell lines that print ``GPU=`` / ``GPUPROC=`` CSV rows."""
    return [
        "if command -v nvidia-smi >/dev/null 2>&1; then",
        (
            "  nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free "
            "--format=csv,noheader,nounits 2>/dev/null | while IFS= read -r line; do "
            '[ -n "$line" ] && echo "GPU=$line"; done'
        ),
        (
            "  nvidia-smi --query-compute-apps=pid,process_name,used_memory "
            "--format=csv,noheader,nounits 2>/dev/null | while IFS= read -r line; do "
            '[ -n "$line" ] && echo "GPUPROC=$line"; done'
        ),
        "else",
        '  echo "GPU_ERROR=nvidia-smi not found"',
        "fi",
    ]


def build_preflight_script(cfg: RemoteControlConfig) -> str:
    """Single read-only SSH check: port occupancy + per-GPU free VRAM + GPU processes."""
    port = int(cfg.port)
    regex = _port_endswith_regex(port)
    return "\n".join(
        [
            "set -u",
            'echo "SSH_USER=$(id -un)"',
            (
                f"if ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {found=1} END {exit !found}'; then "
                "echo PORT_LISTENING=1; else echo PORT_LISTENING=0; fi"
            ),
            (
                f"pids=$(ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {print $0}' | grep -oE 'pid=[0-9]+' | "
                "cut -d= -f2 | sort -u || true)"
            ),
            "for pid in $pids; do",
            '  owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d "[:space:]")',
            '  cmd=$(tr \'\\0\' \' \' < "/proc/$pid/cmdline" 2>/dev/null || true)',
            '  printf "LISTENER=%s\\t%s\\t%s\\n" "$pid" "${owner:-unknown}" "$cmd"',
            "done",
            *_gpu_query_lines(),
            "echo LOG_BEGIN=1",
            (
                f"tail -n {int(cfg.failure_log_tail_lines)} "
                f"{shlex.quote(cfg.remote_log_path)} 2>&1 || true"
            ),
            "echo LOG_END=1",
            "",
        ]
    )


def build_failure_diagnostics_script(
    cfg: RemoteControlConfig, pid: int | None = None
) -> str:
    """Collect process liveness, GPU snapshot, port state and the log tail."""
    port = int(cfg.port)
    regex = _port_endswith_regex(port)
    lines = ["set -u"]
    if pid is not None:
        lines.append(
            f'echo "PID_ALIVE=$(kill -0 {int(pid)} 2>/dev/null && echo 1 || echo 0)"'
        )
    else:
        lines.append('echo "PID_ALIVE="')
    lines.extend(
        [
            (
                f"if ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {found=1} END {exit !found}'; then "
                "echo PORT_LISTENING=1; else echo PORT_LISTENING=0; fi"
            ),
            *_gpu_query_lines(),
            "echo LOG_BEGIN=1",
            (
                f"tail -n {int(cfg.failure_log_tail_lines)} "
                f"{shlex.quote(cfg.remote_log_path)} 2>&1 || true"
            ),
            "echo LOG_END=1",
            "",
        ]
    )
    return "\n".join(lines)


def build_terminate_script(cfg: RemoteControlConfig, pids: list[int]) -> str:
    pid_tokens = " ".join(str(int(pid)) for pid in pids)
    markers = " ".join(shlex.quote(marker) for marker in cfg.required_cmdline_markers)
    grace_iterations = max(1, int(round(cfg.release_grace_sec * 10)))
    kill_wait_iterations = 20
    regex = _port_endswith_regex(cfg.port)
    return "\n".join(
        [
            "set -u",
            "me=$(id -un)",
            f'pids="{pid_tokens}"',
            "for pid in $pids; do",
            '  if [ ! -r "/proc/$pid/cmdline" ]; then echo "GONE=$pid"; continue; fi',
            '  owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d "[:space:]")',
            '  if [ "$owner" != "$me" ]; then echo "SKIP_OWNER=$pid"; continue; fi',
            '  cmd=$(tr \'\\0\' \' \' < "/proc/$pid/cmdline" 2>/dev/null || true)',
            '  lower=$(printf "%s" "$cmd" | tr "[:upper:]" "[:lower:]")',
            "  skip=0",
            f"  for marker in {markers}; do",
            '    printf "%s" "$lower" | grep -Fq -- "$marker" || skip=1',
            "  done",
            '  if [ "$skip" -ne 0 ]; then echo "SKIP_CMDLINE=$pid"; continue; fi',
            '  kill -TERM "$pid" 2>/dev/null && echo "TERM=$pid" || echo "TERM_FAILED=$pid"',
            "done",
            "i=0",
            f'while [ "$i" -lt {grace_iterations} ]; do',
            "  any=0",
            "  for pid in $pids; do",
            '    if kill -0 "$pid" 2>/dev/null; then any=1; fi',
            "  done",
            '  if [ "$any" -eq 0 ]; then break; fi',
            "  sleep 0.1",
            "  i=$((i + 1))",
            "done",
            "for pid in $pids; do",
            '  if kill -0 "$pid" 2>/dev/null; then',
            '    kill -KILL "$pid" 2>/dev/null && echo "KILL=$pid" || echo "KILL_FAILED=$pid"',
            "  fi",
            "done",
            "i=0",
            f'while [ "$i" -lt {kill_wait_iterations} ]; do',
            "  any=0",
            '  for pid in $pids; do kill -0 "$pid" 2>/dev/null && any=1; done',
            '  if [ "$any" -eq 0 ]; then break; fi',
            "  sleep 0.1",
            "  i=$((i + 1))",
            "done",
            'alive=""',
            'for pid in $pids; do kill -0 "$pid" 2>/dev/null && alive="$alive $pid"; done',
            'echo "ALIVE_PIDS=$alive"',
            (
                f"if ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {found=1} END {exit !found}'; then "
                "echo PORT_LISTENING=1; else echo PORT_LISTENING=0; fi"
            ),
            (
                f"code=$(curl -s -m 2 -o /dev/null -w '%{{http_code}}' "
                f"http://127.0.0.1:{int(cfg.port)}/v1/models 2>/dev/null || true)"
            ),
            'echo "MODELS_HTTP=$code"',
            "",
        ]
    )


def build_start_script(cfg: RemoteControlConfig) -> str:
    regex = _port_endswith_regex(cfg.port)
    args = " ".join(shlex.quote(token) for token in shlex.split(cfg.remote_server_args))
    mmproj_line = f"--mmproj {shlex.quote(cfg.remote_mmproj_path)}" if cfg.remote_mmproj_path else ""
    return "\n".join(
        [
            "set -u",
            (
                f"if ss -H -ltnp 2>/dev/null | awk -v re='{regex}' "
                "'$4 ~ re {found=1} END {exit !found}'; then "
                "echo PORT_BUSY=1; exit 3; fi"
            ),
            f"export LD_LIBRARY_PATH={shlex.quote(cfg.remote_ld_library_path)}:${{LD_LIBRARY_PATH:-}}",
            f"cd {shlex.quote(cfg.remote_workdir)} || exit 5",
            (
                f"setsid nohup {shlex.quote(cfg.remote_llama_bin)} "
                f"-m {shlex.quote(cfg.remote_model_path)} "
                f"{mmproj_line} "
                f"--alias {shlex.quote(cfg.model_alias)} "
                f"--host 0.0.0.0 --port {int(cfg.port)} {args} "
                f"> {shlex.quote(cfg.remote_log_path)} 2>&1 < /dev/null &"
            ),
            "pid=$!",
            "sleep 1",
            "alive=0",
            'if kill -0 "$pid" 2>/dev/null; then alive=1; fi',
            'cmd=$(tr \'\\0\' \' \' < "/proc/$pid/cmdline" 2>/dev/null || true)',
            'echo "STARTED_PID=$pid"',
            'echo "ALIVE=$alive"',
            'echo "CMDLINE=$cmd"',
            "",
        ]
    )


def _parse_kv(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and all(ch.isalnum() or ch == "_" for ch in key):
            values[key] = value.strip()
    return values


def parse_inspect_output(stdout: str) -> tuple[dict[str, str], list[RemoteListener]]:
    kv = _parse_kv(stdout)
    listeners: list[RemoteListener] = []
    for line in (stdout or "").splitlines():
        if not line.startswith("LISTENER="):
            continue
        parts = line[len("LISTENER=") :].split("\t", 2)
        if len(parts) != 3 or not parts[0].strip().isdigit():
            continue
        listeners.append(RemoteListener(int(parts[0]), parts[1].strip() or "unknown", parts[2]))
    return kv, listeners


def _parse_listener_lines(stdout: str) -> list[RemoteListener]:
    _, listeners = parse_inspect_output(stdout)
    return listeners


def _parse_gpu_rows(text: str) -> tuple[list[RemoteGpu], list[RemoteGpuProcess]]:
    gpus: list[RemoteGpu] = []
    processes: list[RemoteGpuProcess] = []
    for line in (text or "").splitlines():
        if line.startswith("GPU="):
            parts = [part.strip() for part in line[len("GPU=") :].split(",")]
            if len(parts) < 5 or not parts[0].isdigit():
                continue
            try:
                total_mb, used_mb, free_mb = int(parts[2]), int(parts[3]), int(parts[4])
            except ValueError:
                continue
            gpus.append(
                RemoteGpu(int(parts[0]), parts[1], total_mb, used_mb, free_mb)
            )
        elif line.startswith("GPUPROC="):
            parts = [part.strip() for part in line[len("GPUPROC=") :].split(",")]
            if len(parts) < 3 or not parts[0].isdigit():
                continue
            try:
                used_mb = int(parts[2])
            except ValueError:
                used_mb = 0
            processes.append(RemoteGpuProcess(int(parts[0]), parts[1], used_mb))
    return gpus, processes


def parse_preflight_output(stdout: str) -> RemotePreflight:
    header = stdout or ""
    log_tail = ""
    if "LOG_BEGIN=1" in header:
        header, rest = header.split("LOG_BEGIN=1", 1)
        log_tail = rest.split("LOG_END=1", 1)[0].strip("\n")
    kv = _parse_kv(header)
    gpus, processes = _parse_gpu_rows(header)
    return RemotePreflight(
        ssh_ok=True,
        ssh_user=kv.get("SSH_USER", ""),
        port_listening=kv.get("PORT_LISTENING") == "1",
        listeners=_parse_listener_lines(header),
        gpus=gpus,
        gpu_processes=processes,
        gpu_error=kv.get("GPU_ERROR", ""),
        log_tail=log_tail,
    )


def parse_diagnostics_output(stdout: str) -> RemoteDiagnostics:
    log_tail = ""
    header = stdout or ""
    if "LOG_BEGIN=1" in (stdout or ""):
        header, rest = (stdout or "").split("LOG_BEGIN=1", 1)
        log_tail = rest.split("LOG_END=1", 1)[0].strip("\n")
    kv = _parse_kv(header)
    gpus, processes = _parse_gpu_rows(header)
    pid_alive: bool | None = None
    pid_token = kv.get("PID_ALIVE", "")
    if pid_token in {"0", "1"}:
        pid_alive = pid_token == "1"
    return RemoteDiagnostics(
        ssh_ok=True,
        pid_alive=pid_alive,
        port_listening=kv.get("PORT_LISTENING") == "1",
        gpus=gpus,
        gpu_processes=processes,
        log_tail=log_tail,
    )


def _mb_to_gb(mb: int) -> float:
    return float(mb) / 1024.0


def format_gpu_snapshot(
    gpus: list[RemoteGpu],
    processes: list[RemoteGpuProcess],
    gpu_error: str = "",
) -> str:
    lines: list[str] = []
    for gpu in gpus:
        lines.append(
            f"GPU {gpu.index} {gpu.name}: 总 {gpu.total_mb} MB / "
            f"已用 {gpu.used_mb} MB / 空闲 {gpu.free_mb} MB"
        )
    if not gpus:
        detail = gpu_error or "无 GPU 数据（nvidia-smi 不可用或权限不足）"
        lines.append(f"无法获取显存信息：{detail}")
    if processes:
        lines.append("占卡进程:")
        for proc in processes:
            lines.append(
                f"  PID {proc.pid} {proc.name} "
                f"({_mb_to_gb(proc.used_mb):.1f} GB / {proc.used_mb} MB)"
            )
    else:
        lines.append("占卡进程: 未列出（可能仅存在图形/桌面占用或无权限）")
    return "\n".join(lines)


def classify_failure_category(
    log_tail: str,
    *,
    timed_out: bool = False,
    exit_detected: bool = False,
    ssh_failed: bool = False,
    ssh_timeout: bool = False,
) -> str:
    """Map remote log text / state to a small set of stable failure labels."""
    if ssh_failed:
        return FAILURE_CATEGORY_SSH if ssh_timeout else "SSH 连接失败"
    lowered = (log_tail or "").casefold()
    oom_markers = (
        "out of memory",
        "cudamalloc",
        "cuda error: out of memory",
        "failed to allocate",
        "ggml_backend_cuda_buffer_type_alloc_buffer",
    )
    port_markers = (
        "address already in use",
        "failed to bind",
        "couldn't bind",
        "bind failed",
        "listen failed",
    )
    missing_markers = (
        "no such file or directory",
        "failed to open",
        "cannot open",
        "unable to load model",
        "failed to load model",
        "model file not found",
    )
    if any(marker in lowered for marker in oom_markers):
        return FAILURE_CATEGORY_OOM
    if any(marker in lowered for marker in port_markers):
        return FAILURE_CATEGORY_PORT
    if any(marker in lowered for marker in missing_markers):
        return FAILURE_CATEGORY_MISSING
    if timed_out:
        return FAILURE_CATEGORY_HEALTH_TIMEOUT
    if exit_detected:
        return FAILURE_CATEGORY_PROCESS_EXITED
    return FAILURE_CATEGORY_UNKNOWN


def compose_failure_detail(
    *,
    category: str,
    summary: str,
    gpus: list[RemoteGpu],
    processes: list[RemoteGpuProcess],
    log_tail: str = "",
    log_lines: int = 30,
    gpu_error: str = "",
    extra_lines: list[str] | None = None,
) -> str:
    parts = [
        f"失败原因分类：{category}",
        f"失败摘要：{summary}",
    ]
    if extra_lines:
        parts.extend(str(line) for line in extra_lines if str(line).strip())
    parts.extend(
        [
            "",
            "【服务器显存与占卡进程快照】",
            format_gpu_snapshot(gpus, processes, gpu_error),
            "",
            f"【远端启动日志最后 {int(log_lines)} 行】",
            log_tail.rstrip() if log_tail.strip() else "（未获取到远端启动日志）",
        ]
    )
    return "\n".join(parts)


def select_managed_listeners(inspect: RemoteInspect, cfg: RemoteControlConfig) -> list[RemoteListener]:
    """Keep only listeners owned by the SSH user and matching every marker."""
    markers = [marker.casefold() for marker in cfg.required_cmdline_markers]
    managed: list[RemoteListener] = []
    for listener in inspect.listeners:
        if listener.pid <= 1 or not listener.cmdline:
            continue
        if listener.user != inspect.ssh_user:
            continue
        lowered = listener.cmdline.casefold()
        if all(marker in lowered for marker in markers):
            managed.append(listener)
    return managed


def inspect_remote(
    cfg: RemoteControlConfig,
    *,
    ssh_runner: SshRunner | None = None,
    timeout: float | None = None,
) -> RemoteInspect:
    runner = ssh_runner or _ssh_runner_for(cfg)
    try:
        rc, stdout, stderr = runner(
            build_inspect_script(cfg),
            cfg.ssh_timeout_sec if timeout is None else max(1.0, float(timeout)),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as an error result
        return RemoteInspect(ssh_ok=False, error=f"{type(exc).__name__}: {exc}")
    if rc != 0:
        detail = (stderr or stdout).strip()[-300:]
        return RemoteInspect(ssh_ok=False, error=detail or f"ssh exit {rc}")
    kv, listeners = parse_inspect_output(stdout)
    return RemoteInspect(
        ssh_ok=True,
        ssh_user=kv.get("SSH_USER", ""),
        port_listening=kv.get("PORT_LISTENING") == "1",
        listeners=listeners,
    )


def preflight_start_check(
    cfg: RemoteControlConfig,
    *,
    ssh_runner: SshRunner | None = None,
    timeout: float | None = None,
) -> RemotePreflight:
    """Read-only preflight: port occupancy + GPU memory + occupying processes."""
    runner = ssh_runner or _ssh_runner_for(cfg)
    try:
        rc, stdout, stderr = runner(
            build_preflight_script(cfg),
            cfg.ssh_timeout_sec if timeout is None else max(1.0, float(timeout)),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as an error result
        return RemotePreflight(ssh_ok=False, error=f"{type(exc).__name__}: {exc}")
    if rc != 0:
        detail = (stderr or stdout).strip()[-300:]
        return RemotePreflight(ssh_ok=False, error=detail or f"ssh exit {rc}")
    return parse_preflight_output(stdout)


def collect_failure_diagnostics(
    cfg: RemoteControlConfig,
    *,
    ssh_runner: SshRunner | None = None,
    pid: int | None = None,
    timeout: float | None = None,
) -> RemoteDiagnostics:
    """Fetch PID liveness, GPU snapshot, port state and the remote log tail."""
    runner = ssh_runner or _ssh_runner_for(cfg)
    try:
        rc, stdout, stderr = runner(
            build_failure_diagnostics_script(cfg, pid),
            cfg.ssh_timeout_sec if timeout is None else max(1.0, float(timeout)),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as diagnostics error
        return RemoteDiagnostics(ssh_ok=False, error=f"{type(exc).__name__}: {exc}")
    if rc != 0:
        detail = (stderr or stdout).strip()[-300:]
        return RemoteDiagnostics(ssh_ok=False, error=detail or f"ssh exit {rc}")
    return parse_diagnostics_output(stdout)


def probe_models_online(base_url: str, timeout: float = 3.0) -> tuple[bool, str]:
    sess = requests.Session()
    sess.trust_env = False
    try:
        resp = sess.get(f"{base_url.rstrip('/')}/models", timeout=max(0.2, float(timeout)))
        if resp.status_code == 200:
            return True, "在线"
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:  # noqa: BLE001 - connection not ready
        return False, f"不可达（{exc}）"


def _management_release(
    cfg: RemoteControlConfig, timeout: float
) -> tuple[bool, str]:
    sess = requests.Session()
    sess.trust_env = False
    try:
        resp = sess.post(
            cfg.management_url,
            json={"action": "release", "model": cfg.model_alias, "port": cfg.port},
            timeout=max(0.5, float(timeout)),
        )
        if 200 <= resp.status_code < 300:
            return True, f"管理接口已接受下线请求（HTTP {resp.status_code}）"
        return False, f"管理接口返回 HTTP {resp.status_code}"
    except Exception as exc:  # noqa: BLE001 - fall back to SSH
        return False, f"管理接口调用失败：{type(exc).__name__}: {exc}"


def release_remote_model(
    cfg: RemoteControlConfig,
    *,
    ssh_runner: SshRunner | None = None,
) -> RemoteActionResult:
    """Release only the managed 8001 listener (TERM -> grace -> KILL)."""
    started = time.monotonic()
    deadline = started + max(1.0, cfg.release_timeout_sec)
    runner = ssh_runner or _ssh_runner_for(cfg)

    if cfg.management_url:
        remaining = deadline - time.monotonic()
        ok, detail = _management_release(cfg, max(0.5, min(3.0, remaining)))
        if ok:
            return RemoteActionResult(
                action="release",
                ok=True,
                status="released",
                message=f"远端模型已释放（{detail}）",
                online=False,
                elapsed_sec=round(time.monotonic() - started, 3),
            )

    remaining = deadline - time.monotonic()
    inspect = inspect_remote(cfg, ssh_runner=runner, timeout=min(cfg.ssh_timeout_sec, remaining))
    if not inspect.ssh_ok:
        return RemoteActionResult(
            action="release",
            ok=False,
            status="ssh_failed",
            message=f"SSH 不可达或执行失败：{inspect.error}",
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    if not inspect.port_listening and not inspect.listeners:
        return RemoteActionResult(
            action="release",
            ok=True,
            status="not_running",
            message="远端 8001 端口未运行，无需释放（未执行任何进程操作）",
            port_listening=False,
            online=False,
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    managed = select_managed_listeners(inspect, cfg)
    if not managed:
        summary = ", ".join(
            f"PID {item.pid} ({item.user or 'unknown'})" for item in inspect.listeners
        ) or "未识别到属主 PID"
        return RemoteActionResult(
            action="release",
            ok=False,
            status="unmanaged_listener",
            message=f"8001 被非托管进程占用（{summary}），未执行任何终止操作",
            port_listening=inspect.port_listening,
            elapsed_sec=round(time.monotonic() - started, 3),
        )

    pids = sorted({item.pid for item in managed})
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return RemoteActionResult(
            action="release",
            ok=False,
            status="timeout",
            message="释放操作超时，未发送终止信号",
            pids=pids,
            port_listening=inspect.port_listening,
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    try:
        rc, stdout, stderr = runner(
            build_terminate_script(cfg, pids), max(1.0, remaining)
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as an error result
        return RemoteActionResult(
            action="release",
            ok=False,
            status="failed",
            message=f"释放命令执行异常：{type(exc).__name__}: {exc}",
            pids=pids,
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    if rc != 0:
        detail = (stderr or stdout).strip()[-300:]
        return RemoteActionResult(
            action="release",
            ok=False,
            status="failed",
            message=f"释放命令失败：{detail or f'ssh exit {rc}'}",
            pids=pids,
            port_listening=inspect.port_listening,
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    kv = _parse_kv(stdout)
    alive_pids = [int(token) for token in kv.get("ALIVE_PIDS", "").split() if token.isdigit()]
    port_listening = kv.get("PORT_LISTENING") == "1"
    models_http = kv.get("MODELS_HTTP", "")
    if alive_pids:
        return RemoteActionResult(
            action="release",
            ok=False,
            status="failed",
            message=f"释放后仍有托管 PID 存活：{', '.join(map(str, alive_pids))}",
            pids=pids,
            port_listening=port_listening,
            online=models_http == "200",
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    if port_listening or models_http == "200":
        return RemoteActionResult(
            action="release",
            ok=False,
            status="failed",
            message="已向托管 PID 发送终止信号，但 8001 端口仍在监听",
            pids=pids,
            port_listening=port_listening,
            online=models_http == "200",
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    return RemoteActionResult(
        action="release",
        ok=True,
        status="released",
        message="远端模型已释放（显存已回收）",
        pids=pids,
        port_listening=False,
        online=False,
        elapsed_sec=round(time.monotonic() - started, 3),
    )


def _check_pid_alive(
    runner: SshRunner, pid: int, timeout: float
) -> bool | None:
    script = (
        "set -u\n"
        f'echo "PROC_ALIVE=$(kill -0 {int(pid)} 2>/dev/null && echo 1 || echo 0)"\n'
    )
    try:
        rc, stdout, _stderr = runner(script, timeout)
    except Exception:  # noqa: BLE001 - liveness failure must not abort polling
        return None
    if rc != 0:
        return None
    token = _parse_kv(stdout).get("PROC_ALIVE", "")
    if token == "1":
        return True
    if token == "0":
        return False
    return None


def _poll_start_until_ready(
    cfg: RemoteControlConfig,
    probe: HttpProbe,
    runner: SshRunner,
    pid: int | None,
    *,
    timeout: float,
    cancel_event: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, str, str]:
    """Poll ``/v1/models`` and, for a launched PID, verify it is still alive."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    detail = ""
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return False, "已取消", "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return (
                False,
                f"等待超时（{timeout:g}s）{('：' + detail) if detail else ''}",
                "timeout",
            )
        ok, detail = probe(cfg.base_url, min(3.0, max(0.5, remaining)))
        if ok:
            return True, detail, ""
        if pid is not None:
            alive = _check_pid_alive(runner, pid, min(cfg.ssh_timeout_sec, 5.0))
            if alive is False:
                return False, f"进程 PID {pid} 已退出", "process_exited"
        if cancel_event is not None and cancel_event.is_set():
            return False, "已取消", "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            continue
        sleep(min(max(0.05, cfg.poll_interval_sec), remaining))


def _wait_models_ready(
    cfg: RemoteControlConfig,
    probe: HttpProbe,
    *,
    timeout: float,
    cancel_event: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, str]:
    ok, detail, _reason = _poll_start_until_ready(
        cfg, probe, lambda _script, _timeout: (1, "", ""), None,
        timeout=timeout, cancel_event=cancel_event, sleep=sleep,
    )
    return ok, detail


def _describe_gpu_processes(processes: list[RemoteGpuProcess]) -> str:
    if not processes:
        return "未列出占卡进程"
    return "、".join(
        f"PID {proc.pid} {proc.name} ({_mb_to_gb(proc.used_mb):.1f} GB)"
        for proc in processes
    )


def _failure_detail_for_preflight(
    cfg: RemoteControlConfig,
    preflight: RemotePreflight,
    *,
    category: str,
    summary: str,
    log_tail: str | None = None,
    extra_lines: list[str] | None = None,
) -> str:
    return compose_failure_detail(
        category=category,
        summary=summary,
        gpus=preflight.gpus,
        processes=preflight.gpu_processes,
        log_tail=preflight.log_tail if log_tail is None else log_tail,
        log_lines=cfg.failure_log_tail_lines,
        gpu_error=preflight.gpu_error,
        extra_lines=extra_lines,
    )


def _post_launch_failure_result(
    cfg: RemoteControlConfig,
    runner: SshRunner,
    *,
    pid: int | None,
    timed_out: bool,
    exit_detected: bool,
    summary: str,
    status: str,
    elapsed: float,
    extra_lines: list[str] | None = None,
    pids: list[int] | None = None,
    port_listening: bool | None = None,
) -> RemoteActionResult:
    """Gather remote diagnostics after a failed/timeout launch and classify it."""
    diag = collect_failure_diagnostics(cfg, ssh_runner=runner, pid=pid)
    alive_dead = diag.pid_alive is False
    exit_detected = exit_detected or alive_dead
    effective_timed_out = timed_out and not alive_dead
    category = classify_failure_category(
        diag.log_tail, timed_out=effective_timed_out, exit_detected=exit_detected
    )
    pid_label = f"PID {pid}" if pid is not None else "远端进程"
    if category == FAILURE_CATEGORY_OOM:
        message = f"远端进程 {pid_label} 提前退出：CUDA 显存不足 (OOM)"
        short_message = f"CUDA 显存不足 (OOM)（{pid_label} 提前退出）"
        status = "process_exited"
    elif category == FAILURE_CATEGORY_PORT:
        message = f"远端进程 {pid_label} 提前退出：端口 {cfg.port} 被占用"
        short_message = f"端口 {cfg.port} 被占用（{pid_label} 提前退出）"
        status = "process_exited"
    elif category == FAILURE_CATEGORY_MISSING:
        message = f"远端模型文件或可执行文件不存在（{pid_label} 已退出）"
        short_message = "模型文件/可执行文件不存在"
        status = "process_exited"
    elif category == FAILURE_CATEGORY_HEALTH_TIMEOUT:
        message = summary
        short_message = f"健康检查超时（{cfg.start_ready_timeout_sec:g}s）"
        status = "timeout"
    elif category == FAILURE_CATEGORY_PROCESS_EXITED:
        message = f"远端进程 {pid_label} 在模型接口就绪前退出：{summary}"
        short_message = f"进程提前退出（{pid_label}）"
        status = "process_exited"
    else:
        message = summary
        short_message = summary
    details_extra = list(extra_lines or [])
    if diag.pid_alive is True:
        details_extra.append(f"进程状态：{pid_label} 仍存活")
    elif diag.pid_alive is False:
        details_extra.append(f"进程状态：{pid_label} 已退出")
    else:
        details_extra.append(f"进程状态：{pid_label} 未知（诊断回捞失败）")
    if not diag.ssh_ok:
        details_extra.append(f"诊断回捞失败：{diag.error}")
    detail = compose_failure_detail(
        category=category,
        summary=message,
        gpus=diag.gpus,
        processes=diag.gpu_processes,
        log_tail=diag.log_tail,
        log_lines=cfg.failure_log_tail_lines,
        extra_lines=details_extra,
    )
    return RemoteActionResult(
        action="start",
        ok=False,
        status=status,
        message=message,
        pids=pids if pids is not None else ([pid] if pid is not None else []),
        port_listening=port_listening if port_listening is not None else diag.port_listening,
        online=False,
        elapsed_sec=round(elapsed, 3),
        category=category,
        short_message=short_message,
        detail=detail,
        log_tail=diag.log_tail,
    )


def start_remote_model(
    cfg: RemoteControlConfig,
    *,
    ssh_runner: SshRunner | None = None,
    http_probe: HttpProbe | None = None,
    cancel_event: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RemoteActionResult:
    """Reuse an online model or preflight, launch llama-server, then poll."""
    started = time.monotonic()
    runner = ssh_runner or _ssh_runner_for(cfg)
    probe = http_probe or probe_models_online

    if cancel_event is not None and cancel_event.is_set():
        return RemoteActionResult(action="start", ok=False, status="cancelled", message="已取消启动")

    online, _detail = probe(cfg.base_url, 3.0)
    if online:
        return RemoteActionResult(
            action="start",
            ok=True,
            status="reused",
            message="远端模型已在线，无需重复启动",
            online=True,
            elapsed_sec=round(time.monotonic() - started, 3),
        )

    preflight = preflight_start_check(
        cfg, ssh_runner=runner, timeout=cfg.ssh_timeout_sec
    )
    if not preflight.ssh_ok:
        error = preflight.error or "unknown ssh failure"
        lowered = error.casefold()
        is_timeout = "timeout" in lowered or "timed out" in lowered or "超时" in error
        category = classify_failure_category(
            "", ssh_failed=True, ssh_timeout=is_timeout
        )
        message = f"SSH 不可达或执行失败：{error}"
        short_message = (
            f"SSH 连接超时（{cfg.ssh_target}）"
            if is_timeout
            else f"SSH 连接失败（{cfg.ssh_target}）"
        )
        detail = compose_failure_detail(
            category=category,
            summary=message,
            gpus=[],
            processes=[],
            log_lines=cfg.failure_log_tail_lines,
            extra_lines=["提示：SSH 未连通，无法读取远端 nvidia-smi 与启动日志。"],
        )
        return RemoteActionResult(
            action="start",
            ok=False,
            status="ssh_failed",
            message=message,
            elapsed_sec=round(time.monotonic() - started, 3),
            category=category,
            short_message=short_message,
            detail=detail,
        )

    if preflight.port_listening:
        inspect = RemoteInspect(
            ssh_ok=True,
            ssh_user=preflight.ssh_user,
            port_listening=True,
            listeners=preflight.listeners,
        )
        managed = select_managed_listeners(inspect, cfg)
        if not managed:
            if preflight.listeners:
                listener_summary = ", ".join(
                    f"PID {item.pid} {item.user or 'unknown'} "
                    f"({(item.cmdline or '')[:80]})"
                    for item in preflight.listeners
                )
                first_pid = preflight.listeners[0].pid
                short_message = f"端口 {cfg.port} 被占用（PID {first_pid}）"
            else:
                listener_summary = "未识别到监听 PID（可能无权限读取 ss -p）"
                short_message = f"端口 {cfg.port} 被占用"
            message = (
                f"{cfg.port} 端口被非托管进程占用（{listener_summary}），未启动新进程"
            )
            detail = _failure_detail_for_preflight(
                cfg,
                preflight,
                category=FAILURE_CATEGORY_PORT,
                summary=message,
                extra_lines=["未执行任何终止操作，也未启动新进程。"],
            )
            return RemoteActionResult(
                action="start",
                ok=False,
                status="port_busy",
                message=message,
                port_listening=True,
                online=False,
                elapsed_sec=round(time.monotonic() - started, 3),
                category=FAILURE_CATEGORY_PORT,
                short_message=short_message,
                detail=detail,
            )
        pid = managed[0].pid
        ready, why, reason = _poll_start_until_ready(
            cfg,
            probe,
            runner,
            pid,
            timeout=cfg.start_ready_timeout_sec,
            cancel_event=cancel_event,
            sleep=sleep,
        )
        if ready:
            return RemoteActionResult(
                action="start",
                ok=True,
                status="reused",
                message="远端模型已在线（端口已监听且模型接口就绪）",
                pids=[pid],
                port_listening=True,
                online=True,
                elapsed_sec=round(time.monotonic() - started, 3),
            )
        if reason == "cancelled":
            return RemoteActionResult(
                action="start", ok=False, status="cancelled", message="已取消启动",
                elapsed_sec=round(time.monotonic() - started, 3),
            )
        return _post_launch_failure_result(
            cfg,
            runner,
            pid=pid,
            timed_out=reason == "timeout",
            exit_detected=reason == "process_exited",
            summary=f"{cfg.port} 端口已监听（PID {pid}）但模型接口未就绪：{why}",
            status="waiting_timeout",
            elapsed=time.monotonic() - started,
            extra_lines=["端口已被本机托管进程监听，未重复启动新进程。"],
            pids=[pid],
            port_listening=True,
        )

    max_free = preflight.max_free_mb
    if max_free is not None and max_free < cfg.min_free_vram_mb:
        free_gb = _mb_to_gb(max_free)
        need_gb = _mb_to_gb(cfg.min_free_vram_mb)
        processes_text = _describe_gpu_processes(preflight.gpu_processes)
        message = (
            f"服务器显存不足（当前最大空闲 {free_gb:.1f} GB < 启动所需 {need_gb:.1f} GB），"
            f"当前占卡进程：{processes_text}"
        )
        short_message = f"显存不足（空闲 {free_gb:.1f}GB < {need_gb:.1f}GB）"
        detail = _failure_detail_for_preflight(
            cfg,
            preflight,
            category=FAILURE_CATEGORY_VRAM,
            summary=message,
            extra_lines=[f"启动前预检已阻断，未执行 setsid nohup，未占用额外显存。"],
        )
        return RemoteActionResult(
            action="start",
            ok=False,
            status="preflight_vram_insufficient",
            message=message,
            online=False,
            elapsed_sec=round(time.monotonic() - started, 3),
            category=FAILURE_CATEGORY_VRAM,
            short_message=short_message,
            detail=detail,
        )

    try:
        rc, stdout, stderr = runner(build_start_script(cfg), cfg.start_ssh_timeout_sec)
    except Exception as exc:  # noqa: BLE001 - surfaced as an error result
        lowered = str(exc).casefold()
        is_timeout = isinstance(exc, subprocess.TimeoutExpired) or "timeout" in lowered
        category = classify_failure_category(
            "", ssh_failed=True, ssh_timeout=is_timeout
        )
        message = f"启动命令执行异常：{type(exc).__name__}: {exc}"
        detail = compose_failure_detail(
            category=category,
            summary=message,
            gpus=preflight.gpus,
            processes=preflight.gpu_processes,
            log_lines=cfg.failure_log_tail_lines,
            gpu_error=preflight.gpu_error,
        )
        return RemoteActionResult(
            action="start",
            ok=False,
            status="failed",
            message=message,
            elapsed_sec=round(time.monotonic() - started, 3),
            category=category,
            short_message=f"启动命令异常（{type(exc).__name__}）",
            detail=detail,
        )
    kv = _parse_kv(stdout)
    pid_text = kv.get("STARTED_PID", "")
    pid = int(pid_text) if pid_text.isdigit() else None
    if rc != 0 or pid is None:
        raw_detail = (stderr or stdout).strip()[-300:]
        diag = collect_failure_diagnostics(cfg, ssh_runner=runner, pid=None)
        category = classify_failure_category(
            diag.log_tail,
            exit_detected=True,
        )
        if kv.get("PORT_BUSY") == "1":
            category = FAILURE_CATEGORY_PORT
        if category == FAILURE_CATEGORY_OOM:
            message = "远端启动命令失败：日志识别为 CUDA 显存不足 (OOM)"
            short_message = "CUDA 显存不足 (OOM)"
        elif category == FAILURE_CATEGORY_PORT:
            message = f"{cfg.port} 端口被占用，远端启动脚本未启动新进程"
            short_message = f"端口 {cfg.port} 被占用"
        elif category == FAILURE_CATEGORY_MISSING:
            message = "远端启动命令失败：模型文件或可执行文件不存在"
            short_message = "模型文件/可执行文件不存在"
        else:
            message = f"远端启动命令失败：{raw_detail or f'ssh exit {rc}'}"
            short_message = f"远端启动命令失败（exit {rc}）"
        detail = compose_failure_detail(
            category=category,
            summary=message,
            gpus=diag.gpus or preflight.gpus,
            processes=diag.gpu_processes or preflight.gpu_processes,
            log_tail=diag.log_tail,
            log_lines=cfg.failure_log_tail_lines,
            gpu_error=diag.error,
            extra_lines=[
                f"启动命令输出：{raw_detail or '(empty)'}",
                "提示：启动脚本未返回有效 STARTED_PID，未接管任何进程。",
            ],
        )
        return RemoteActionResult(
            action="start",
            ok=False,
            status="failed",
            message=message,
            elapsed_sec=round(time.monotonic() - started, 3),
            category=category,
            short_message=short_message,
            detail=detail,
            log_tail=diag.log_tail,
        )

    cmdline = kv.get("CMDLINE", "")
    markers = [marker.casefold() for marker in cfg.required_cmdline_markers]
    if kv.get("ALIVE") != "1" or not all(marker in cmdline.casefold() for marker in markers):
        return _post_launch_failure_result(
            cfg,
            runner,
            pid=pid,
            timed_out=False,
            exit_detected=kv.get("ALIVE") != "1",
            summary=f"远端进程 PID {pid} 未存活或命令行未匹配托管标识，未接管",
            status="failed",
            elapsed=time.monotonic() - started,
            pids=[pid],
        )

    ready, why, reason = _poll_start_until_ready(
        cfg,
        probe,
        runner,
        pid,
        timeout=cfg.start_ready_timeout_sec,
        cancel_event=cancel_event,
        sleep=sleep,
    )
    if ready:
        return RemoteActionResult(
            action="start",
            ok=True,
            status="started",
            message=f"远端模型已启动并在线（PID {pid}）",
            pids=[pid],
            port_listening=True,
            online=True,
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    if reason == "cancelled":
        return RemoteActionResult(
            action="start", ok=False, status="cancelled", message="已取消启动",
            pids=[pid],
            elapsed_sec=round(time.monotonic() - started, 3),
        )
    return _post_launch_failure_result(
        cfg,
        runner,
        pid=pid,
        timed_out=reason == "timeout",
        exit_detected=reason == "process_exited",
        summary=f"远端进程已启动（PID {pid}），但模型接口未就绪：{why}",
        status="timeout" if reason == "timeout" else "failed",
        elapsed=time.monotonic() - started,
        pids=[pid],
    )


__all__ = [
    "FAILURE_CATEGORY_HEALTH_TIMEOUT",
    "FAILURE_CATEGORY_MISSING",
    "FAILURE_CATEGORY_OOM",
    "FAILURE_CATEGORY_PORT",
    "FAILURE_CATEGORY_PROCESS_EXITED",
    "FAILURE_CATEGORY_SSH",
    "FAILURE_CATEGORY_UNKNOWN",
    "FAILURE_CATEGORY_VRAM",
    "RemoteActionResult",
    "RemoteControlConfig",
    "RemoteDiagnostics",
    "RemoteGpu",
    "RemoteGpuProcess",
    "RemoteInspect",
    "RemoteListener",
    "RemotePreflight",
    "build_failure_diagnostics_script",
    "build_inspect_script",
    "build_preflight_script",
    "build_start_script",
    "build_terminate_script",
    "classify_failure_category",
    "collect_failure_diagnostics",
    "compose_failure_detail",
    "format_gpu_snapshot",
    "inspect_remote",
    "load_remote_control_config",
    "parse_diagnostics_output",
    "parse_inspect_output",
    "parse_preflight_output",
    "preflight_start_check",
    "probe_models_online",
    "release_remote_model",
    "run_ssh_command",
    "select_managed_listeners",
    "start_remote_model",
]
