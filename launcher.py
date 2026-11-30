# -*- coding: utf-8 -*-
"""One-click launcher for the Hikrobot capture console and Docker inference container."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTAINER_NAME = os.environ.get("STEEL_INFERENCE_CONTAINER", "steel-inference")
CANDIDATE_IMAGES = (
    os.environ.get("STEEL_INFERENCE_IMAGE", "").strip(),
    "steel-inference:yolo-world-fp16-20261126-r1",
    "steel-inference:world-seg-m-v1",
    "kch71325466/steel-inference:world-seg-m-v1",
)
INFERENCE_PORT = int(os.environ.get("STEEL_INFERENCE_PORT", "8766"))
INFERENCE_URL = f"http://127.0.0.1:{INFERENCE_PORT}"
WEB_PORT = int(os.environ.get("STEEL_WEB_PORT", "8765"))


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _log(tag: str, message: str) -> None:
    print(f"[{tag}] {message}", flush=True)


def _find_docker_cli() -> str | None:
    found = shutil.which("docker")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates = [
        Path(local_app) / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe",
        Path(prog_files) / "Docker" / "Docker" / "resources" / "bin" / "docker.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _find_docker_desktop() -> Path | None:
    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates = [
        Path(local_app) / "Programs" / "DockerDesktop" / "Docker Desktop.exe",
        Path(prog_files) / "Docker" / "Docker" / "Docker Desktop.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _run(cmd: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _docker_ready(docker: str) -> bool:
    try:
        return _run([docker, "info"], timeout=8).returncode == 0
    except Exception:
        return False


def ensure_docker_daemon(docker: str, timeout_s: int = 90) -> bool:
    if _docker_ready(docker):
        return True
    desktop = _find_docker_desktop()
    if desktop is None:
        _log("ERROR", "Docker 引擎未运行，且未找到 Docker Desktop.exe，请先手动启动 Docker Desktop。")
        return False
    _log("DOCKER", f"Docker 引擎未运行，正在启动 Docker Desktop ({desktop})...")
    try:
        subprocess.Popen([str(desktop)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        _log("ERROR", f"启动 Docker Desktop 失败: {exc}")
        return False
    deadline = time.monotonic() + timeout_s
    step = 0
    while time.monotonic() < deadline:
        if _docker_ready(docker):
            _log("DOCKER", "Docker 引擎已就绪。")
            return True
        step += 1
        if step % 3 == 0:
            remain = max(0, int(deadline - time.monotonic()))
            _log("DOCKER", f"等待 Docker 引擎就绪... (剩余 {remain} 秒)")
        time.sleep(2)
    _log("ERROR", f"等待 Docker 引擎超时（{timeout_s} 秒）。")
    return False


def _http_json(url: str, timeout: float = 2.5) -> tuple[int, dict | None]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace"))
        except Exception:
            body = None
        return exc.code, body
    except Exception:
        return 0, None


def _wait_inference_healthy(timeout_s: int = 90) -> bool:
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        code, data = _http_json(f"{INFERENCE_URL}/health", timeout=2.0)
        if code == 200 and isinstance(data, dict) and data.get("status") == "ok":
            backends = data.get("backends") or {}
            ready = [name for name, info in backends.items() if isinstance(info, dict) and info.get("available")]
            _log("推理服务", f"模型容器就绪 ({INFERENCE_URL})，可用后端: {', '.join(ready) or 'ok'}")
            return True
        now = time.monotonic()
        if now - last_log >= 5.0:
            remain = max(0, int(deadline - now))
            _log("推理服务", f"正在加载 TensorRT 模型引擎，请稍候... (剩余 {remain} 秒)")
            last_log = now
        time.sleep(1.5)
    _log("ERROR", f"推理服务在 {timeout_s} 秒内未就绪，请运行 `docker logs {CONTAINER_NAME}` 查看日志。")
    return False


def _pick_image(docker: str) -> str | None:
    for image in CANDIDATE_IMAGES:
        if not image:
            continue
        if _run([docker, "image", "inspect", image], timeout=10).returncode == 0:
            return image
    return None


def _sync_inference_code(docker: str) -> None:
    synced = []
    for filename in ("app.py", "backends.py", "pipeline.py"):
        local_file = ROOT / "inference_service" / filename
        if not local_file.is_file():
            continue
        cp = _run(
            [docker, "cp", str(local_file), f"{CONTAINER_NAME}:/service/inference_service/{filename}"],
            timeout=15,
        )
        if cp.returncode == 0:
            synced.append(filename)
    if synced:
        _log("推理服务", f"已同步最新推理代码至模型容器: {', '.join(synced)}")


def ensure_inference_container() -> bool:
    # Fast path: inference service already healthy on port 8766.
    code, data = _http_json(f"{INFERENCE_URL}/health", timeout=2.0)
    if code == 200 and isinstance(data, dict) and data.get("status") == "ok":
        backends = data.get("backends") or {}
        ready = [name for name, info in backends.items() if isinstance(info, dict) and info.get("available")]
        _log("推理服务", f"模型服务已在运行 ({INFERENCE_URL})，可用后端: {', '.join(ready) or 'ok'}")
        return True

    docker = _find_docker_cli()
    if docker is None:
        _log("ERROR", "未找到 docker 命令，无法自动启动模型容器。")
        return False

    if not ensure_docker_daemon(docker):
        return False

    inspect = _run(
        [docker, "inspect", "-f", "{{.State.Status}}", CONTAINER_NAME],
        timeout=10,
    )
    if inspect.returncode == 0:
        state = inspect.stdout.strip().lower()
        if state == "running":
            _log("推理服务", f"容器 {CONTAINER_NAME} 已运行，正在等待健康检查通过...")
        else:
            _log("推理服务", f"检测到已有容器 {CONTAINER_NAME} (状态: {state})，正在启动...")
            _sync_inference_code(docker)
            start = _run([docker, "start", CONTAINER_NAME], timeout=30)
            if start.returncode != 0:
                _log("ERROR", f"启动容器 {CONTAINER_NAME} 失败: {start.stderr.strip() or start.stdout.strip()}")
                return False
    else:
        image = _pick_image(docker)
        if image is None:
            _log("ERROR", f"未找到模型容器 {CONTAINER_NAME}，也未找到本地推理镜像（如 {CANDIDATE_IMAGES[1]}）。")
            return False
        _log("推理服务", f"正在使用镜像 {image} 创建并启动模型容器 {CONTAINER_NAME}...")
        create = _run(
            [
                docker, "create",
                "--name", CONTAINER_NAME,
                "--gpus", "all",
                "-p", f"127.0.0.1:{INFERENCE_PORT}:8766",
                "-e", "PIPE_INFERENCE_BACKENDS=tensorrt",
                image,
            ],
            timeout=30,
        )
        if create.returncode != 0:
            _log("ERROR", f"创建容器失败: {create.stderr.strip() or create.stdout.strip()}")
            return False
        _sync_inference_code(docker)
        start = _run([docker, "start", CONTAINER_NAME], timeout=30)
        if start.returncode != 0:
            _log("ERROR", f"启动容器失败: {start.stderr.strip() or start.stdout.strip()}")
            return False

    return _wait_inference_healthy()


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _find_listening_pids(port: int) -> list[int]:
    if os.name != "nt":
        return []
    res = _run(
        [
            "powershell", "-NoProfile", "-Command",
            f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue).OwningProcess",
        ],
        timeout=10,
    )
    pids: list[int] = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            pid = int(line)
            if pid > 0 and pid not in pids:
                pids.append(pid)
    return pids


def _stop_existing_server(port: int) -> bool:
    pids = _find_listening_pids(port)
    if not pids:
        return not _is_port_open(port)
    for pid in pids:
        _log("控制台", f"正在停止旧服务进程 PID={pid}...")
        _run(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=15)
    for _ in range(20):
        if not _is_port_open(port):
            return True
        time.sleep(0.25)
    return not _is_port_open(port)


def _handle_existing_console(port: int, *, restart: bool, no_browser: bool) -> bool:
    """Return True if we should proceed to launch a new server, False to exit cleanly."""
    if not _is_port_open(port):
        return True
    code, health = _http_json(f"http://127.0.0.1:{port}/api/health", timeout=2.0)
    is_our_console = code == 200 and isinstance(health, dict) and health.get("ok") is True
    if not is_our_console:
        _log("WARN", f"端口 {port} 已被其他程序占用，采集控制台将自动寻找下一个可用端口。")
        return True

    if restart:
        if _stop_existing_server(port):
            return True
        _log("ERROR", f"无法释放端口 {port}，请手动关闭旧进程后重试。")
        return False

    print()
    _log("控制台", f"检测到海康采集控制台已在 http://127.0.0.1:{port} 运行。")
    print("  [R] 停止旧进程并重启控制台（推荐：应用最新代码）")
    print("  [O] 保留当前运行中的控制台，直接打开页面")
    print("  [Q] 退出")
    try:
        choice = input("请选择 [R/O/Q]（直接回车默认 R）: ").strip().lower()
    except EOFError:
        choice = "o"
    if choice in ("", "r"):
        if _stop_existing_server(port):
            return True
        _log("ERROR", f"无法释放端口 {port}，请手动关闭旧窗口后重试。")
        return False
    if choice == "o":
        if not no_browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        return False
    return False


def main() -> int:
    _configure_console()
    parser = argparse.ArgumentParser(description="海康四相机采集与流水线检测一键启动器")
    parser.add_argument("--port", type=int, default=WEB_PORT, help="Web 控制台端口，默认 8765")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument("--restart", action="store_true", help="若端口已有旧控制台进程则直接重启")
    parser.add_argument("--skip-docker", action="store_true", help="跳过 Docker 模型容器启动")
    parser.add_argument("--check-only", action="store_true", help="仅检查 Python 与模型容器状态，不启动控制台")
    args = parser.parse_args()

    print("=" * 68)
    print("海康四相机钢管采集与流水线检测 · 一键启动")
    print(f"项目目录: {ROOT}")
    print(f"Python  : {sys.executable}")
    print("=" * 68)

    if not args.skip_docker:
        ok = ensure_inference_container()
        if not ok:
            if args.check_only:
                return 1
            print()
            _log("WARN", "Docker 推理容器未能就绪（采图功能仍可使用，但流水线 AI 分割不可用）。")
            try:
                ans = input("是否继续启动采集控制台？[Y/N]（直接回车默认 Y）: ").strip().lower()
            except EOFError:
                ans = "y"
            if ans == "n":
                return 1

    if args.check_only:
        _log("检查完成", f"环境正常（控制台端口 {args.port} 状态: {'运行中' if _is_port_open(args.port) else '未运行'}）。")
        return 0

    if not _handle_existing_console(args.port, restart=args.restart, no_browser=args.no_browser):
        return 0

    _log("控制台", f"正在启动本地 Web 控制台: http://127.0.0.1:{args.port}")
    _log("控制台", f"流水线检测直达地址    : http://127.0.0.1:{args.port}/?view=inspection")
    _log("控制台", f"推理服务地址          : {INFERENCE_URL}")
    cmd = [sys.executable, "-u", str(ROOT / "server.py"), "--port", str(args.port)]
    if args.no_browser:
        cmd.append("--no-browser")
    try:
        completed = subprocess.run(cmd, cwd=str(ROOT), check=False)
        return int(completed.returncode)
    except KeyboardInterrupt:
        print("\n已停止。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
