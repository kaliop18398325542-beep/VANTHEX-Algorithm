"""HTTP entry point for the VANTHEX reference inference runtime.

Run with trained weights:
  vanthex-runtime --weights model.json --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from .runtime import RuntimeConfig, RuntimeOverloadedError, VANTHEXRuntime


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start the VANTHEX inference runtime")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--weights", type=Path, help="trained VANTHEX weight JSON")
    weights.add_argument(
        "--allow-untrained", action="store_true",
        help="explicitly start with random initialization for runtime smoke tests only",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-width", type=int, default=32)
    parser.add_argument("--max-sequence-length", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--feedforward-width", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--max-concurrent-requests", type=int, default=1)
    parser.add_argument("--max-pending-requests", type=int, default=8)
    parser.add_argument("--request-timeout", type=float, default=30.0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--disable-kv-cache", action="store_true")
    return parser


def _handler_for(runtime: VANTHEXRuntime):
    class Handler(BaseHTTPRequestHandler):
        server_version = "VANTHEXRuntime/0.1"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send(404, {"error": "not_found"})
                return
            snapshot = asdict(runtime.snapshot())
            status = 200 if snapshot["state"] == "ready" else 503
            self._send(status, {"ok": status == 200, "runtime": snapshot})

        def do_POST(self) -> None:
            if self.path not in ("/generate", "/generate/stream"):
                self._send(404, {"error": "not_found"})
                return
            streaming = self.path == "/generate/stream"
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1_048_576:
                    self._send(413, {"error": "request_body_too_large_or_empty"})
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict) or not isinstance(payload.get("prompt"), str):
                    self._send(400, {"error": "prompt_must_be_a_string"})
                    return
                kwargs = {
                    key: payload[key]
                    for key in ("max_new_tokens", "temperature", "top_k", "seed")
                    if key in payload
                }
                if streaming:
                    events = runtime.stream_generate(payload["prompt"], **kwargs)
                    first = next(events, None)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    try:
                        for event in ([first] if first is not None else []):
                            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                            self.wfile.flush()
                        for event in events:
                            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                            self.wfile.flush()
                    finally:
                        events.close()
                else:
                    result = runtime.generate(payload["prompt"], **kwargs)
                    self._send(200, {"ok": True, "result": result})
            except (UnicodeError, json.JSONDecodeError, ValueError) as error:
                self._send(400, {"error": str(error)})
            except RuntimeOverloadedError as error:
                self._send(503, {"error": str(error)})
            except RuntimeError as error:
                self._send(503, {"error": str(error)})
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                self._send(500, {"error": "internal_runtime_error"})

        def log_message(self, format: str, *args) -> None:
            # Keep the default server quiet; metrics are available at /health.
            return

    return Handler


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    try:
        config = RuntimeConfig(
            model_width=args.model_width,
            max_sequence_length=args.max_sequence_length,
            num_layers=args.layers,
            feedforward_width=args.feedforward_width,
            num_heads=args.num_heads,
            max_concurrent_requests=args.max_concurrent_requests,
            max_pending_requests=args.max_pending_requests,
            request_timeout_seconds=args.request_timeout,
            max_new_tokens=args.max_new_tokens,
            use_kv_cache=not args.disable_kv_cache,
            allow_untrained=args.allow_untrained,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    runtime = VANTHEXRuntime(config=config, weights_path=args.weights)
    runtime.start()
    server = ThreadingHTTPServer((args.host, args.port), _handler_for(runtime))
    server.daemon_threads = True
    try:
        print(json.dumps({
            "event": "runtime_ready",
            "host": args.host,
            "port": args.port,
            "runtime": asdict(runtime.snapshot()),
        }, ensure_ascii=False))
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        runtime.close(wait=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
