"""Single-command launcher for Enterprise Agentic RAG (setup + backend + frontend)."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"
REQUIREMENTS = ROOT / "requirements.txt"

CORE_DISTRIBUTIONS = (
    "fastapi",
    "uvicorn",
    "streamlit",
    "langgraph",
    "portkey-ai",
    "qdrant-client",
    "flashrank",
    "nemoguardrails",
    "langchain-google-genai",
    "logfire",
)

REQUIRED_ENV_KEYS = (
    "GROQ_API_KEY",
    "PORTKEY_API_KEY",
    "QDRANT_API_KEY",
    "QDRANT_CLUSTER_ENDPOINT",
    "GEMINI_API_KEY",
)


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _deps_installed(python_exe: Path) -> bool:
    """Fast (<0.2s) metadata check — avoids importing heavy ML/LLM libraries."""
    dists = ", ".join(repr(d) for d in CORE_DISTRIBUTIONS)
    check_code = (
        "import importlib.metadata as m; "
        f"[m.version(d) for d in ({dists},)]"
    )
    res = subprocess.run(
        [str(python_exe), "-c", check_code],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def _ensure_python(force_venv: bool) -> Path:
    if not force_venv:
        for candidate in (ROOT / ".venv", ROOT / "tenvv"):
            py = _venv_python(candidate)
            if py.exists() and (candidate / "pyvenv.cfg").exists() and _deps_installed(py):
                print(f"[setup] Using virtual environment: {candidate.name}")
                return py

        sys_py = Path(sys.executable)
        if _deps_installed(sys_py):
            print(f"[setup] Using current Python (dependencies already installed): {sys_py}")
            return sys_py

    venv_dir = ROOT / ".venv"
    py = _venv_python(venv_dir)
    if not py.exists() or not (venv_dir / "pyvenv.cfg").exists():
        if venv_dir.exists():
            shutil.rmtree(venv_dir, ignore_errors=True)
        print(f"[setup] Creating virtual environment at {venv_dir} (first run only)...")
        subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)], cwd=ROOT)
    return py


def _ensure_dependencies(python_exe: Path, force_install: bool) -> None:
    if not force_install and _deps_installed(python_exe):
        print("[setup] All core dependencies verified.")
        return

    print(f"[setup] Installing dependencies from {REQUIREMENTS.name} (this may take a few minutes on first run)...")
    subprocess.check_call(
        [str(python_exe), "-m", "pip", "install", "--upgrade", "pip"],
        cwd=ROOT,
    )
    subprocess.check_call(
        [str(python_exe), "-m", "pip", "install", "-r", str(REQUIREMENTS)],
        cwd=ROOT,
    )


def _ensure_env_file() -> list[str]:
    if not ENV_FILE.exists():
        if ENV_EXAMPLE.exists():
            shutil.copyfile(ENV_EXAMPLE, ENV_FILE)
            print("[setup] Created .env from .env.example — fill in your API keys before querying.")
        else:
            print("[warn] Neither .env nor .env.example found.")
            return list(REQUIRED_ENV_KEYS)

    values: dict[str, str] = {}
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")

    missing = [k for k in REQUIRED_ENV_KEYS if not values.get(k)]
    if missing:
        print(f"[warn] Missing or empty required .env keys: {', '.join(missing)}")
    else:
        print("[setup] Required .env keys verified.")
    return missing


def _wait_for_backend(url: str, proc: subprocess.Popen[bytes], timeout_s: int = 120) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    return False


def _terminate(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup and run Enterprise Agentic RAG.")
    parser.add_argument("--setup-only", action="store_true", help="Verify/install dependencies and .env without launching servers.")
    parser.add_argument("--install", action="store_true", help="Force reinstall requirements.txt.")
    parser.add_argument("--venv", action="store_true", help="Force creating/using local .venv even if global Python has deps.")
    parser.add_argument("--evals", action="store_true", help="Launch the RAGAS Evaluation Streamlit app instead of the chat UI.")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI backend port (default: 8000).")
    parser.add_argument("--ui-port", type=int, default=8501, help="Streamlit UI port (default: 8501).")
    args = parser.parse_args()

    python_exe = _ensure_python(force_venv=args.venv)
    _ensure_dependencies(python_exe, force_install=args.install)
    _ensure_env_file()

    if args.setup_only:
        print("[setup] Setup complete.")
        return 0

    env = os.environ.copy()
    env.setdefault("BACKEND_URL", f"http://127.0.0.1:{args.backend_port}")

    backend_cmd = [
        str(python_exe), "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1", "--port", str(args.backend_port),
    ]
    ui_target = "evals/app.py" if args.evals else "ui/app.py"
    frontend_cmd = [
        str(python_exe), "-m", "streamlit", "run", ui_target,
        "--server.port", str(args.ui_port),
    ]

    backend_proc: subprocess.Popen[bytes] | None = None
    frontend_proc: subprocess.Popen[bytes] | None = None

    def _handle_signal(_sig, _frame):
        print("\n[run] Shutting down backend and frontend...")
        _terminate(frontend_proc)
        _terminate(backend_proc)
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        print(f"[run] Starting FastAPI backend on http://127.0.0.1:{args.backend_port} ...")
        backend_proc = subprocess.Popen(backend_cmd, cwd=ROOT, env=env)

        health_url = f"http://127.0.0.1:{args.backend_port}/"
        if not _wait_for_backend(health_url, backend_proc, timeout_s=120):
            print("[error] Backend failed to start or timed out. Check logs above.")
            _terminate(backend_proc)
            return 1

        print(f"[run] Backend is live! Starting Streamlit UI ({ui_target}) on http://localhost:{args.ui_port} ...")
        frontend_proc = subprocess.Popen(frontend_cmd, cwd=ROOT, env=env)

        while True:
            if backend_proc.poll() is not None:
                print(f"[error] Backend exited with code {backend_proc.returncode}.")
                return backend_proc.returncode or 1
            if frontend_proc.poll() is not None:
                print(f"[run] Frontend exited with code {frontend_proc.returncode}.")
                return frontend_proc.returncode or 0
            time.sleep(1)
    finally:
        _terminate(frontend_proc)
        _terminate(backend_proc)


if __name__ == "__main__":
    raise SystemExit(main())
