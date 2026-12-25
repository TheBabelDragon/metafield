"""Genesis Observatory HTTP server (stdlib only)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from ..observation.api import ObservationAPI
from ..ecosystem import Ecosystem

STATIC_DIR = Path(__file__).parent / "static"


class ObservatoryHandler(BaseHTTPRequestHandler):
    api: ObservationAPI = None  # type: ignore
    ecosystem: Ecosystem = None  # type: ignore

    def log_message(self, fmt: str, *args) -> None:
        pass

    def _json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _html(self, path: Path) -> None:
        if not path.exists():
            self.send_error(404)
            return
        data = path.read_bytes()
        ctype = "text/html"
        if path.suffix == ".js":
            ctype = "application/javascript"
        elif path.suffix == ".css":
            ctype = "text/css"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            self._html(STATIC_DIR / "index.html")
            return
        if path.startswith("/static/"):
            self._html(STATIC_DIR / path[len("/static/"):])
            return
        api = self.api
        if api is None:
            self._json(503, {"error": "observation API not attached"})
            return
        if path == "/api/v1/telemetry":
            self._json(200, api.telemetry())
        elif path == "/api/v1/overview":
            self._json(200, api.get_overview())
        elif path.startswith("/api/v1/population/"):
            name = path.split("/")[-1]
            snap = api.get_population(name)
            self._json(200 if snap else 404, snap or {"error": "population not found"})
        elif path.startswith("/api/v1/organism/"):
            oid = path.split("/")[-1]
            detail = qs.get("detail", ["0"])[0] == "1"
            org = api.get_organism(oid, detail=detail)
            self._json(200 if org else 404, org or {"error": "organism not found"})
        elif path.startswith("/api/v1/lineage/"):
            oid = path.split("/")[-1]
            depth = int(qs.get("depth", ["4"])[0])
            lin = api.get_lineage(oid, depth=depth)
            self._json(200 if lin else 404, lin or {"error": "organism not found"})
        elif path == "/api/v1/events":
            since = qs.get("since")
            since_g = int(since[0]) if since else None
            et = qs.get("type", [None])[0]
            limit = int(qs.get("limit", ["100"])[0])
            self._json(200, api.get_events(since_generation=since_g, event_type=et, limit=limit))
        elif path == "/api/v1/diversity":
            pop = qs.get("population", [None])[0]
            self._json(200, api.get_diversity_metrics(pop))
        elif path.startswith("/api/v1/landscape/"):
            name = path.split("/")[-1]
            data = api.get_fitness_landscape(name)
            self._json(200 if data else 404, data or {"error": "population not found"})
        elif path == "/api/v1/version":
            self._json(200, {"api_version": api.version, "service": "genesis-observatory"})
        else:
            self._json(404, {"error": "not found", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid json"})
            return
        eco, api = self.ecosystem, self.api
        if eco is None or api is None:
            self._json(503, {"error": "ecosystem not attached"})
            return
        if path == "/api/v1/control/step":
            n = int(payload.get("generations", 1))
            results = [eco.step() for _ in range(n)]
            overview = api.refresh()
            self._json(200, {"steps": n, "last": results[-1] if results else None, "overview": overview})
        elif path == "/api/v1/control/checkpoint":
            paths = eco.checkpoint(notes=payload.get("notes", "observatory"))
            self._json(200, {"checkpoints": paths})
        elif path == "/api/v1/control/refresh":
            self._json(200, api.refresh())
        else:
            self._json(404, {"error": "not found"})


def create_app(api: ObservationAPI, ecosystem: Ecosystem):
    handler = type("BoundHandler", (ObservatoryHandler,), {})
    handler.api = api
    handler.ecosystem = ecosystem
    return handler


class ObservatoryServer:
    def __init__(self, ecosystem: Ecosystem, api: Optional[ObservationAPI] = None,
                 host: str = "127.0.0.1", port: int = 8765):
        self.ecosystem = ecosystem
        self.api = api or ObservationAPI()
        self.api.attach(ecosystem)
        self.host = host
        self.port = port
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, background: bool = True) -> str:
        handler = create_app(self.api, self.ecosystem)
        self._server = ThreadingHTTPServer((self.host, self.port), handler)
        url = f"http://{self.host}:{self.port}/"
        if background:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        else:
            print(f"Genesis Observatory serving at {url}")
            self._server.serve_forever()
        return url

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server = None
