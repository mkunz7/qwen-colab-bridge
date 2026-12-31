"""Auto-managed SSH port forward to the Colab T4 Ollama server."""

from __future__ import annotations

import atexit
import os
import socket
import subprocess
import threading
import time


class SSHTunnelManager:
    """Maintains a dedicated loopback SSH forward (ControlMaster=no) to colab-t4."""

    def __init__(self, ssh_host: str = "colab-t4", remote_port: int = 11434) -> None:
        self.ssh_host = ssh_host
        self.remote_port = remote_port
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._local_port: int | None = None
        atexit.register(self.close)

    @staticmethod
    def _find_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _port_open(port: int, timeout: float = 0.5) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                return True
        except OSError:
            return False

    def ensure_url(self) -> str:
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._local_port is not None
                and self._port_open(self._local_port)
            ):
                return f"http://127.0.0.1:{self._local_port}"

            self._terminate_locked()
            local_port = self._find_free_port()
            cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=3",
                "-N",
                "-L",
                f"127.0.0.1:{local_port}:127.0.0.1:{self.remote_port}",
                self.ssh_host,
            ]
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
            }
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=clean_env,
            )
            self._local_port = local_port

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    stderr = (
                        self._proc.stderr.read().decode(errors="replace").strip()
                        if self._proc.stderr
                        else ""
                    )
                    self._terminate_locked()
                    raise RuntimeError(
                        f"SSH tunnel to {self.ssh_host} exited early: {stderr or 'unknown error'}"
                    )
                if self._port_open(local_port, timeout=0.3):
                    return f"http://127.0.0.1:{local_port}"
                time.sleep(0.2)

            self._terminate_locked()
            raise RuntimeError(
                f"Timed out waiting for SSH tunnel to {self.ssh_host} on port {local_port}"
            )

    def _terminate_locked(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        self._local_port = None

    def close(self) -> None:
        with self._lock:
            self._terminate_locked()
