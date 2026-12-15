#!/usr/bin/env python3
"""Measure TCP throughput between a client container and the Flower server."""

from __future__ import annotations

import argparse
import socket
import time


DEFAULT_BYTES = 10_500_000  # 10.5 MB (decimal)
CHUNK_BYTES = 256 * 1024


def listen(host: str, port: int, expected_bytes: int) -> None:
    received = 0
    started = time.perf_counter()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(1)
        print(f"Listening on {host}:{port}; expecting {expected_bytes} bytes", flush=True)
        connection, address = listener.accept()
        with connection:
            print(f"Accepted {address[0]}:{address[1]}", flush=True)
            started = time.perf_counter()
            while received < expected_bytes:
                chunk = connection.recv(min(CHUNK_BYTES, expected_bytes - received))
                if not chunk:
                    break
                received += len(chunk)
    elapsed = time.perf_counter() - started
    mbps = (received * 8) / elapsed / 1_000_000 if elapsed else 0.0
    print(f"received_bytes={received}")
    print(f"elapsed_seconds={elapsed:.6f}")
    print(f"throughput_mbit_s={mbps:.3f}")
    if received != expected_bytes:
        raise SystemExit(f"Expected {expected_bytes} bytes, received {received}")


def send(host: str, port: int, total_bytes: int) -> None:
    payload = b"x" * CHUNK_BYTES
    sent = 0
    with socket.create_connection((host, port), timeout=30) as connection:
        started = time.perf_counter()
        while sent < total_bytes:
            chunk = payload[: min(len(payload), total_bytes - sent)]
            connection.sendall(chunk)
            sent += len(chunk)
        connection.shutdown(socket.SHUT_WR)
        elapsed = time.perf_counter() - started
    mbps = (sent * 8) / elapsed / 1_000_000 if elapsed else 0.0
    print(f"sent_bytes={sent}")
    print(f"elapsed_seconds={elapsed:.6f}")
    print(f"throughput_mbit_s={mbps:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    listener = subparsers.add_parser("listen", help="receive one TCP transfer")
    listener.add_argument("--host", default="0.0.0.0")
    listener.add_argument("--port", type=int, default=9999)
    listener.add_argument("--bytes", type=int, default=DEFAULT_BYTES)

    sender = subparsers.add_parser("send", help="send one TCP transfer")
    sender.add_argument("--host", default="server")
    sender.add_argument("--port", type=int, default=9999)
    sender.add_argument("--bytes", type=int, default=DEFAULT_BYTES)

    args = parser.parse_args()
    if args.mode == "listen":
        listen(args.host, args.port, args.bytes)
    else:
        send(args.host, args.port, args.bytes)


if __name__ == "__main__":
    main()
