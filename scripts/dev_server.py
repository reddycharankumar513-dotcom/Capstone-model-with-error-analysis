"""Local development server mirroring Vercel static + Python /api/* routing."""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = ROOT / "public"
API_DIR = ROOT / "api"

sys.path.insert(0, str(API_DIR))
import health as health_mod  # noqa: E402
import predict as predict_mod  # noqa: E402


class LocalVercelHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC_DIR), **kwargs)

    def _dispatch_api(self, method: str) -> bool:
        path = urlparse(self.path).path.rstrip("/")
        if path == "/api/predict" and hasattr(predict_mod.handler, method):
            getattr(predict_mod.handler, method)(self)
            return True
        if path == "/api/health" and hasattr(health_mod.handler, method):
            getattr(health_mod.handler, method)(self)
            return True
        return False

    def do_GET(self) -> None:  # noqa: N802
        if not self._dispatch_api("do_GET"):
            super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if not self._dispatch_api("do_POST"):
            self.send_error(404, "Endpoint not found")

    def do_OPTIONS(self) -> None:  # noqa: N802
        if not self._dispatch_api("do_OPTIONS"):
            self.send_error(404, "Endpoint not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local server for Churn Error Analysis app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), LocalVercelHandler)
    print(f"Serving Churn Model & Error Analysis app at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
