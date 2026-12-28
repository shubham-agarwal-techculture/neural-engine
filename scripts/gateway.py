"""Ollama-compatible gateway that applies a faster default context."""

from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_BASE = os.environ.get("NEURAL_ENGINE_OLLAMA", "http://127.0.0.1:11434")
LISTEN_HOST = os.environ.get("NEURAL_ENGINE_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("NEURAL_ENGINE_PORT", "11435"))
DEFAULT_NUM_CTX = int(os.environ.get("NEURAL_ENGINE_NUM_CTX", "8192"))
DEFAULT_KEEP_ALIVE = os.environ.get("NEURAL_ENGINE_KEEP_ALIVE", "30m")

GENERATE_PATHS = {"/api/generate", "/api/chat"}
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def apply_speed_defaults(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    if path not in GENERATE_PATHS:
        return payload
    options = dict(payload.get("options") or {})
    options.setdefault("num_ctx", DEFAULT_NUM_CTX)
    payload = dict(payload)
    payload["options"] = options
    payload.setdefault("keep_alive", DEFAULT_KEEP_ALIVE)
    return payload


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("gateway: " + (format % args) + "\n")

    def do_GET(self) -> None:
        self._proxy(b"")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path in GENERATE_PATHS and body:
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                body = json.dumps(apply_speed_defaults(self.path, payload)).encode("utf-8")
        self._proxy(body)

    def do_DELETE(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        self._proxy(body)

    def _proxy(self, body: bytes) -> None:
        url = OLLAMA_BASE.rstrip("/") + self.path
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in HOP_BY_HOP
        }
        request = Request(url, data=body or None, headers=headers, method=self.command)
        try:
            with urlopen(request, timeout=600) as response:
                self._write_stream(response.status, response.headers, response)
        except HTTPError as exc:
            self._write_stream(exc.code, exc.headers, exc)
        except URLError as exc:
            data = json.dumps({"error": f"ollama unreachable: {exc}"}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def _write_stream(self, status: int, headers: Any, source: Any) -> None:
        self.send_response(status)
        content_type = headers.get("Content-Type", "application/json")
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = source.read(8192)
            if not chunk:
                break
            self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
            self.wfile.write(chunk)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True


def main() -> None:
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), GatewayHandler)
    print(
        f"Neural Engine gateway on http://{LISTEN_HOST}:{LISTEN_PORT} -> {OLLAMA_BASE} "
        f"(default num_ctx={DEFAULT_NUM_CTX})"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
