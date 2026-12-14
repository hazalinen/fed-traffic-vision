"""Temporary client used to verify connectivity and serialized GPU access."""

import fcntl
import os
import socket
import time
from datetime import datetime, timezone


def log(message: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp}] [{os.environ.get('CLIENT_ID', 'unknown')}] {message}", flush=True)


def connect_to_server(address: str, attempts: int = 30) -> None:
    host, port_text = address.rsplit(":", 1)
    port = int(port_text)
    last_error = None

    for attempt in range(1, attempts + 1):
        try:
            with socket.create_connection((host, port), timeout=5) as connection:
                connection.sendall(f"hello from {os.environ.get('CLIENT_ID', 'unknown')}\n".encode())
                response = connection.makefile("rb").readline().decode("utf-8", errors="replace").strip()
                log(f"Server replied: {response}")
                return
        except OSError as error:
            last_error = error
            log(f"Connection attempt {attempt}/{attempts} failed: {error}")
            if attempt < attempts:
                time.sleep(2)

    raise ConnectionError(f"Could not connect to {address} after {attempts} attempts") from last_error


def main() -> None:
    import torch

    if torch.cuda.is_available():
        log(f"CUDA available: True; GPU: {torch.cuda.get_device_name(0)}")
    else:
        log("CUDA available: False; GPU: unavailable")

    connect_to_server(os.environ.get("SERVER_ADDRESS", "server:8080"))

    lock_path = os.environ.get("GPU_LOCK_FILE", "/locks/gpu.lock")
    # Keep opening, locking, simulation, and unlock/close inside try/finally.
    lock_file = None
    locked = False
    try:
        lock_file = open(lock_path, "a+")
        log(f"Waiting for GPU lock: {lock_path}")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        locked = True
        log("GPU lock acquired; starting 2.5-second training simulation")
        time.sleep(2.5)
        log("Training simulation complete")
    finally:
        if locked and lock_file is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            log("GPU lock released")
        if lock_file is not None:
            lock_file.close()


if __name__ == "__main__":
    main()

