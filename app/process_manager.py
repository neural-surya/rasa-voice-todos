"""
Process Manager
===============
Manages the RASA server subprocess and NLU training background thread.
All state is module-level so it persists for the Flask app's lifetime.
"""

import glob
import os
import shutil
import subprocess
import threading
import time

import requests

# ── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RASA_DIR   = os.path.join(BASE_DIR, "rasa")
MODELS_DIR = os.path.join(RASA_DIR, "models")
AUDIO_DIR  = os.path.join(BASE_DIR, "test_audio")

# ── State ─────────────────────────────────────────────────────────────────────

_lock              = threading.Lock()
_rasa_server_proc  = None          # subprocess.Popen or None

_training = {
    "status":      "idle",          # idle | running | done | error
    "log":         [],              # list of output lines
    "started_at":  None,
    "finished_at": None,
    "return_code": None,
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_rasa_bin() -> str | None:
    """
    Locate the rasa executable.
    Priority: RASA_VENV env var → ./venv-rasa → system PATH.
    """
    venv_root = os.environ.get("RASA_VENV", os.path.join(BASE_DIR, "venv-rasa"))
    candidate = os.path.join(venv_root, "bin", "rasa")
    if os.path.exists(candidate):
        return candidate
    return shutil.which("rasa")   # fall back to system rasa if available


def list_models() -> list[str]:
    """Return model filenames sorted newest-first."""
    if not os.path.isdir(MODELS_DIR):
        return []
    return [
        os.path.basename(p)
        for p in sorted(glob.glob(os.path.join(MODELS_DIR, "*.tar.gz")), reverse=True)
    ]


def is_rasa_running() -> bool:
    """Return True if the RASA HTTP server answers on its status endpoint."""
    url = os.environ.get("RASA_URL", "http://localhost:5005")
    try:
        r = requests.get(f"{url}/status", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── RASA server management ────────────────────────────────────────────────────

def start_rasa_server() -> dict:
    global _rasa_server_proc

    if is_rasa_running():
        return {"success": True, "message": "RASA server is already running (external process)"}

    with _lock:
        if _rasa_server_proc and _rasa_server_proc.poll() is None:
            return {"success": True, "message": "RASA server already managed by this app"}

        rasa_bin = get_rasa_bin()
        if not rasa_bin:
            return {
                "success": False,
                "error": (
                    "rasa executable not found.\n"
                    "Create a venv: python3.10 -m venv venv-rasa\n"
                    "Then: source venv-rasa/bin/activate && pip install rasa==3.6.21"
                ),
            }

        models = list_models()
        if not models:
            return {
                "success": False,
                "error": "No trained model found. Train RASA NLU first.",
            }

        cmd = [
            rasa_bin, "run",
            "--enable-api", "--port", "5005",
            "--cors", "*",
            "--quiet",
        ]
        try:
            _rasa_server_proc = subprocess.Popen(
                cmd, cwd=RASA_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            # Wait up to 8 s for the server to come up
            for _ in range(16):
                time.sleep(0.5)
                if is_rasa_running():
                    return {"success": True, "pid": _rasa_server_proc.pid,
                            "message": f"RASA server started (PID {_rasa_server_proc.pid})"}
                if _rasa_server_proc.poll() is not None:
                    out = _rasa_server_proc.stdout.read().decode()
                    return {"success": False, "error": f"RASA exited early:\n{out[:800]}"}

            return {"success": False, "error": "RASA did not respond within 8 s"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}


def start_rasa_server_docker(image: str = "rasa/rasa:3.6.21-full") -> dict:
    global _rasa_server_proc

    if is_rasa_running():
        return {"success": True, "message": "RASA server is already running"}

    with _lock:
        if _rasa_server_proc and _rasa_server_proc.poll() is None:
            return {"success": True, "message": "RASA server already managed by this app"}

        docker_bin = shutil.which("docker")
        if not docker_bin:
            return {
                "success": False,
                "error": (
                    "docker executable not found.\n"
                    "Install Docker Desktop: https://docs.docker.com/desktop/\n"
                    "Then pre-pull the image: docker pull rasa/rasa:3.6.21-full"
                ),
            }

        cmd = [
            docker_bin, "run", "--rm",
            "-v", f"{RASA_DIR}:/app",
            "-p", "5005:5005",
            image,
            "run", "--enable-api", "--cors", "*", "--port", "5005",
        ]
        try:
            _rasa_server_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            # Wait up to 6 s to catch immediate failures (wrong image name, port clash, etc.)
            for _ in range(12):
                time.sleep(0.5)
                if is_rasa_running():
                    return {
                        "success": True,
                        "pid": _rasa_server_proc.pid,
                        "message": f"RASA started via Docker (PID {_rasa_server_proc.pid})",
                    }
                if _rasa_server_proc.poll() is not None:
                    out = _rasa_server_proc.stdout.read().decode()
                    return {"success": False, "error": f"Docker exited early:\n{out[:800]}"}

            # Process is still alive but not yet answering — likely pulling the image
            return {
                "success": True,
                "pid": _rasa_server_proc.pid,
                "message": (
                    f"Docker container is starting (PID {_rasa_server_proc.pid}). "
                    "This can take up to 60 s on the first run while Docker pulls the image. "
                    "Watch the status indicator."
                ),
            }
        except Exception as exc:
            return {"success": False, "error": str(exc)}


def stop_rasa_server() -> dict:
    global _rasa_server_proc
    with _lock:
        # ── Case 1: process started (and still tracked) by this app ──────────
        if _rasa_server_proc and _rasa_server_proc.poll() is None:
            _rasa_server_proc.terminate()
            try:
                _rasa_server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _rasa_server_proc.kill()
            _rasa_server_proc = None
            return {"success": True, "message": "RASA server stopped"}

        # ── Case 2: Docker container on port 5005 (external / app restarted) ─
        docker_bin = shutil.which("docker")
        if docker_bin:
            try:
                r = subprocess.run(
                    [docker_bin, "ps",
                     "--filter", "publish=5005",
                     "--format", "{{.ID}}"],
                    capture_output=True, text=True, timeout=10,
                )
                ids = [c.strip() for c in r.stdout.splitlines() if c.strip()]
                if ids:
                    for cid in ids:
                        subprocess.run([docker_bin, "stop", cid],
                                       capture_output=True, timeout=30)
                    return {
                        "success": True,
                        "message": f"Stopped Docker container(s): {', '.join(ids)}",
                    }
            except Exception:
                pass

        # ── Case 3: external non-Docker process we cannot control ────────────
        if is_rasa_running():
            return {
                "success": False,
                "error": (
                    "RASA is running as an external process not managed by this app. "
                    "Stop it manually (e.g. kill the terminal running 'rasa run')."
                ),
            }

        return {"success": False, "error": "RASA server is not running"}


# ── Training ──────────────────────────────────────────────────────────────────

def _train_worker():
    global _training

    rasa_bin = get_rasa_bin()
    if not rasa_bin:
        with _lock:
            _training["log"].append("ERROR: rasa executable not found\n")
            _training["status"]      = "error"
            _training["finished_at"] = time.time()
        return

    cmd = [rasa_bin, "train", "nlu"]
    with _lock:
        _training["log"].append(f"$ {' '.join(cmd)}\n\n")

    try:
        proc = subprocess.Popen(
            cmd, cwd=RASA_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        for line in proc.stdout:
            with _lock:
                _training["log"].append(line)
        proc.wait()

        with _lock:
            _training["return_code"] = proc.returncode
            _training["status"]      = "done" if proc.returncode == 0 else "error"
            _training["finished_at"] = time.time()
            _training["log"].append(
                f"\n{'Training complete ✓' if proc.returncode == 0 else 'Training failed ✗'}\n"
            )
    except Exception as exc:
        with _lock:
            _training["log"].append(f"\nException: {exc}\n")
            _training["status"]      = "error"
            _training["finished_at"] = time.time()


def _train_worker_docker(image: str):
    global _training

    docker_bin = shutil.which("docker")
    if not docker_bin:
        with _lock:
            _training["log"].append("ERROR: docker executable not found\n")
            _training["status"]      = "error"
            _training["finished_at"] = time.time()
        return

    cmd = [
        docker_bin, "run", "--rm",
        "-v", f"{RASA_DIR}:/app",
        image,
        "train", "nlu",
    ]
    with _lock:
        _training["log"].append(f"$ {' '.join(cmd)}\n\n")

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        for line in proc.stdout:
            with _lock:
                _training["log"].append(line)
        proc.wait()

        with _lock:
            _training["return_code"] = proc.returncode
            _training["status"]      = "done" if proc.returncode == 0 else "error"
            _training["finished_at"] = time.time()
            _training["log"].append(
                f"\n{'Training complete ✓' if proc.returncode == 0 else 'Training failed ✗'}\n"
            )
    except Exception as exc:
        with _lock:
            _training["log"].append(f"\nException: {exc}\n")
            _training["status"]      = "error"
            _training["finished_at"] = time.time()


def start_training(docker_image: str = "") -> dict:
    global _training
    with _lock:
        if _training["status"] == "running":
            return {"success": False, "error": "Training already in progress"}
        _training = {
            "status":      "running",
            "log":         [],
            "started_at":  time.time(),
            "finished_at": None,
            "return_code": None,
        }

    if docker_image:
        t = threading.Thread(target=_train_worker_docker, args=(docker_image,), daemon=True)
    else:
        t = threading.Thread(target=_train_worker, daemon=True)
    t.start()
    return {"success": True, "message": "Training started in background"}


def get_training_state() -> dict:
    with _lock:
        return {
            "status":      _training["status"],
            "log":         list(_training["log"]),
            "started_at":  _training["started_at"],
            "finished_at": _training["finished_at"],
            "return_code": _training["return_code"],
        }
