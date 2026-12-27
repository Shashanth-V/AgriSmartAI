"""Find a free local port for the web app (used by the start scripts)."""
from __future__ import annotations

import socket


def find_free_port(start: int = 8501, end: int = 8520) -> int | None:
    for port in range(start, end + 1):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    return None


if __name__ == "__main__":
    port = find_free_port()
    if port is not None:
        print(port)
