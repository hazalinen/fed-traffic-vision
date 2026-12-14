"""Temporary TCP server used to verify the Docker network skeleton."""

import socketserver


class ClientHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        message = self.rfile.readline().decode("utf-8", errors="replace").strip()
        # Compose's TCP healthcheck only connects and closes without sending data.
        if not message:
            return
        print(f"Received from {self.client_address}: {message}", flush=True)
        self.wfile.write(f"ACK {message}\n".encode("utf-8"))


class ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with ReusableTCPServer(("0.0.0.0", 8080), ClientHandler) as server:
        print("Temporary server listening on 0.0.0.0:8080", flush=True)
        server.serve_forever()

