"""Vercel Python serverless function for churn prediction."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import sys

# Ensure sibling module import works cleanly under Vercel Python runtime
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _predictor import predict_churn  # noqa: E402


def _send_json(req_handler: BaseHTTPRequestHandler, status_code: int, body: dict) -> None:
    encoded = json.dumps(body).encode("utf-8")
    req_handler.send_response(status_code)
    req_handler.send_header("Content-Type", "application/json; charset=utf-8")
    req_handler.send_header("Access-Control-Allow-Origin", "*")
    req_handler.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
    req_handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    req_handler.send_header("Content-Length", str(len(encoded)))
    req_handler.end_headers()
    req_handler.wfile.write(encoded)


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self) -> None:  # noqa: N802
        _send_json(self, 204, {})

    def do_POST(self) -> None:  # noqa: N802
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            if not isinstance(payload, dict):
                _send_json(self, 400, {"error": "Request body must be a JSON object."})
                return

            threshold_raw = payload.get("threshold", 0.5)
            threshold = float(threshold_raw)
            result = predict_churn(payload, threshold=threshold)
            _send_json(self, 200, result)
        except ValueError as exc:
            _send_json(self, 400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            _send_json(self, 500, {"error": f"Prediction failed: {exc}"})
