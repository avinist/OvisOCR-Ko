"""Local drag-and-drop web server for OvisOCR3-Ko (stdlib only, zero extra web frameworks)."""

from __future__ import annotations

import base64
import io
import json
import sys
import threading
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from . import DEFAULT_PROMPT, __version__
from .runtime import clean_ocr_markdown, normalize_server_url, ocr_image_bytes

UI_HTML_PATH = Path(__file__).parent / "ui" / "index.html"


def render_pdf_bytes(pdf_bytes: bytes, dpi: int = 200) -> list[tuple[int, bytes]]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_bytes)
    scale = dpi / 72.0
    pages: list[tuple[int, bytes]] = []
    for idx in range(len(pdf)):
        pil_img = pdf[idx].render(scale=scale).to_pil().convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        pages.append((idx + 1, buf.getvalue()))
    pdf.close()
    return pages


def serve_web_ui(
    llama_url: str,
    model_name: str,
    quant: str,
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
) -> None:
    ui_bytes = UI_HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return  # keep stderr clean

        def _send_json(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ui_bytes)))
                self.end_headers()
                self.wfile.write(ui_bytes)
                return
            if self.path in ("/api/health", "/health"):
                self._send_json(
                    {
                        "status": "ok",
                        "version": __version__,
                        "model": model_name,
                        "quant": quant,
                        "llama_url": llama_url,
                    }
                )
                return
            if self.path == "/v1/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {"id": "OvisOCR3-Ko", "object": "model", "owned_by": "avinist"},
                            {"id": model_name, "object": "model", "owned_by": "avinist"},
                        ],
                    }
                )
                return
            self._send_json({"status": "error", "error": "Not found"}, status=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json({"status": "error", "error": "Invalid JSON body"}, status=400)
                return

            if self.path == "/api/render-pdf":
                try:
                    pdf_bytes = base64.b64decode(data["pdf_b64"])
                    pages = render_pdf_bytes(pdf_bytes, dpi=int(data.get("dpi", 180)))
                    self._send_json(
                        {
                            "status": "ok",
                            "pages": [
                                {"page": pno, "image_b64": base64.b64encode(img).decode("ascii")}
                                for pno, img in pages
                            ],
                        }
                    )
                except Exception as exc:
                    self._send_json({"status": "error", "error": str(exc)}, status=500)
                return

            if self.path == "/api/ocr":
                try:
                    img_bytes = base64.b64decode(data["image_b64"])
                    mime = data.get("mime", "image/png")
                    md, elapsed = ocr_image_bytes(
                        server_url=llama_url,
                        image_bytes=img_bytes,
                        mime=mime,
                        model_name=model_name,
                    )
                    self._send_json({"status": "ok", "markdown": md, "elapsed_s": elapsed})
                except Exception as exc:
                    self._send_json({"status": "error", "error": str(exc)}, status=500)
                return

            if self.path == "/v1/chat/completions":
                # OpenAI-compatible proxy for Microsoft MarkItDown (llm_client) & OpenAI SDK callers
                try:
                    data.setdefault("temperature", 0.0)
                    data.setdefault("max_tokens", 8192)
                    data.setdefault("dry_multiplier", 0.6)
                    data.setdefault("dry_base", 1.75)
                    data.setdefault("dry_allowed_length", 16)
                    data.setdefault("chat_template_kwargs", {"enable_thinking": False})
                    for msg in data.get("messages", []):
                        content = msg.get("content")
                        if isinstance(content, list):
                            for part in content:
                                if isinstance(part, dict) and part.get("type") == "text":
                                    t = (part.get("text") or "").strip().lower()
                                    if "write a detailed caption for this image" in t:
                                        part["text"] = DEFAULT_PROMPT
                    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
                    req = urllib.request.Request(
                        normalize_server_url(llama_url) + "/v1/chat/completions",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        raw = resp.read()
                        if not data.get("stream"):
                            try:
                                parsed = json.loads(raw.decode("utf-8"))
                                for ch in parsed.get("choices", []):
                                    msg = ch.get("message")
                                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                                        msg["content"] = clean_ocr_markdown(msg["content"])
                                raw = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                            except Exception:
                                pass
                        self.send_response(resp.status)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Length", str(len(raw)))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        self.wfile.write(raw)
                except Exception as exc:
                    self._send_json({"error": {"message": str(exc)}}, status=500)
                return

            self._send_json({"status": "error", "error": "Not found"}, status=404)

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"\nOvisOCR3-Ko Web UI running at {url}", file=sys.stderr)
    print("Drop a PDF, PNG, JPG, or press Cmd/Ctrl+V to paste a screenshot. Press Ctrl+C to stop.\n", file=sys.stderr)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down OvisOCR3-Ko...", file=sys.stderr)
    finally:
        server.server_close()
