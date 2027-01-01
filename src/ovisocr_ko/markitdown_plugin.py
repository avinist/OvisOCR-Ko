"""Official Microsoft MarkItDown plugin for OvisOCR3-Ko.

Usage:
    # 1. With MarkItDown plugin discovery:
    markitdown --use-plugins scan.png

    # 2. In Python:
    from markitdown import MarkItDown
    md = MarkItDown(enable_plugins=True)
    result = md.convert("scan.pdf")
    print(result.text_content)

    # 3. Or via MarkItDown's built-in OpenAI llm_client pointed at the running app:
    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:7860/v1", api_key="local")  # or :7861 for Desktop App
    md = MarkItDown(llm_client=client, llm_model="OvisOCR3-Ko")
"""

from __future__ import annotations

import io
import json
import os
from typing import Any, BinaryIO, Optional

from PIL import Image

from .runtime import (
    ensure_models,
    markitdown_config_candidates,
    normalize_server_url,
    ocr_image_bytes,
    start_llama_server,
    wait_for_health,
)

__plugin_interface_version__ = 1

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_ENDPOINTS = (
    "http://127.0.0.1:7860",  # ovisko serve
    "http://127.0.0.1:7861",  # OvisKo Desktop App (Tauri llama-server)
)


def _configured_endpoints() -> list[str]:
    """Read enabled endpoints from markitdown.json (written by CLI or OvisKo Desktop)."""
    out: list[str] = []
    for cfg_path in markitdown_config_candidates():
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if data.get("enabled") and isinstance(data.get("endpoint"), str) and data["endpoint"].strip():
                norm = normalize_server_url(data["endpoint"])
                if norm not in out:
                    out.append(norm)
        except Exception:
            continue
    return out


def _find_running_server() -> Optional[str]:
    candidates: list[str] = []
    env_url = os.environ.get("OVISOCR_SERVER_URL")
    if env_url and env_url.strip():
        candidates.append(normalize_server_url(env_url))
    for ep in _configured_endpoints():
        if ep not in candidates:
            candidates.append(ep)
    for ep in DEFAULT_ENDPOINTS:
        if ep not in candidates:
            candidates.append(ep)
    for url in candidates:
        if wait_for_health(url, timeout_s=0.6):
            return url
    return None


def _ocr_pages_via_backend(pages: list[tuple[bytes, str]]) -> list[str]:
    """OCR one or more images, reusing a single llama-server instance across all pages."""
    url = _find_running_server()
    handle = None
    try:
        if not url:
            model_path, mmproj_path = ensure_models(quant=os.environ.get("OVISOCR_QUANT", "Q8_0"))
            handle = start_llama_server(model_path=model_path, mmproj_path=mmproj_path)
            url = handle.url
        results: list[str] = []
        for img_bytes, mime in pages:
            md, _ = ocr_image_bytes(server_url=url, image_bytes=img_bytes, mime=mime)
            results.append(md)
        return results
    finally:
        if handle is not None:
            handle.stop()


def register_converters(markitdown: Any, **kwargs: Any) -> None:
    """Register OvisOCR3-Ko DocumentConverter with Microsoft MarkItDown."""
    from markitdown import DocumentConverter, DocumentConverterResult, StreamInfo

    class OvisOCR3KoConverter(DocumentConverter):
        def accepts(self, file_stream: BinaryIO, stream_info: StreamInfo, **kw: Any) -> bool:
            ext = (stream_info.extension or "").lower()
            mime = (stream_info.mimetype or "").lower()
            if ext in IMAGE_EXTS or mime.startswith("image/"):
                return True
            if ext == ".pdf" or mime == "application/pdf":
                return True
            return False

        def convert(self, file_stream: BinaryIO, stream_info: StreamInfo, **kw: Any) -> DocumentConverterResult:
            ext = (stream_info.extension or "").lower()
            mime = (stream_info.mimetype or "").lower()
            raw = file_stream.read()

            if ext == ".pdf" or mime == "application/pdf":
                import pypdfium2 as pdfium

                pdf = pdfium.PdfDocument(raw)
                scale = 200 / 72.0
                rendered: list[tuple[bytes, str]] = []
                for idx in range(len(pdf)):
                    pil_img = pdf[idx].render(scale=scale).to_pil().convert("RGB")
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    rendered.append((buf.getvalue(), "image/png"))
                pdf.close()
                page_mds = _ocr_pages_via_backend(rendered)
                return DocumentConverterResult(markdown="\n\n---\n\n".join(page_mds))

            # Image
            with Image.open(io.BytesIO(raw)) as img:
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")
                md = _ocr_pages_via_backend([(buf.getvalue(), "image/png")])[0]
            return DocumentConverterResult(markdown=md)

    markitdown.register_converter(OvisOCR3KoConverter(), priority=0.0)
