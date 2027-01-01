"""Runtime management: GGUF downloads, llama-server lifecycle, PDF rendering, and OCR inference."""

from __future__ import annotations

import base64
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

from . import DEFAULT_PROMPT, GGUF_REPO, MMPROJ_FILES, MODEL_FILES


class RuntimeErrorWithFix(Exception):
    def __init__(self, code: str, message: str, fix: str, exit_code: int = 1, transient: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.exit_code = exit_code
        self.transient = transient


def normalize_server_url(url: str) -> str:
    """Normalize an OvisKo / llama-server URL to its base origin (strip trailing '/' and '/v1')."""
    u = url.strip().rstrip("/")
    if u.lower().endswith("/v1"):
        u = u[:-3].rstrip("/")
    return u


def cache_dir() -> Path:
    env = os.environ.get("OVISOCR_CACHE_DIR")
    if env:
        base = Path(env)
    else:
        sys_name = platform.system()
        if sys_name == "Darwin":
            base = Path.home() / "Library" / "Caches" / "ovisocr-ko"
        elif sys_name == "Windows":
            local_app = os.environ.get("LOCALAPPDATA")
            base = (Path(local_app) if local_app else Path.home() / "AppData" / "Local") / "ovisocr-ko"
        else:
            xdg_cache = os.environ.get("XDG_CACHE_HOME")
            base = (Path(xdg_cache) if xdg_cache else Path.home() / ".cache") / "ovisocr-ko"
    base.mkdir(parents=True, exist_ok=True)
    return base


def config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        base = Path(xdg) / "ovisocr-ko"
    else:
        sys_name = platform.system()
        if sys_name == "Darwin":
            base = Path.home() / "Library" / "Application Support" / "ovisocr-ko"
        elif sys_name == "Windows":
            appdata = os.environ.get("APPDATA")
            base = (Path(appdata) if appdata else Path.home() / "AppData" / "Roaming") / "ovisocr-ko"
        else:
            base = Path.home() / ".config" / "ovisocr-ko"
    return base


def markitdown_config_candidates() -> list[Path]:
    """Return candidate paths for markitdown.json (platform config dir + legacy ~/.config)."""
    cands = [
        config_dir() / "markitdown.json",
        Path.home() / ".config" / "ovisocr-ko" / "markitdown.json",
    ]
    out: list[Path] = []
    for p in cands:
        if p not in out:
            out.append(p)
    return out


def find_llama_server() -> Optional[str]:
    env_bin = os.environ.get("OVISOCR_LLAMA_SERVER")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("llama-server")
    if found:
        return found
    is_win = platform.system() == "Windows"
    bin_name = "llama-server.exe" if is_win else "llama-server"
    candidates: list[Path] = [cache_dir() / "bin" / bin_name]
    if is_win:
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links" / bin_name)
        candidates.append(Path.home() / "scoop" / "shims" / bin_name)
    else:
        candidates.extend(
            [
                Path("/opt/homebrew/bin") / bin_name,
                Path("/usr/local/bin") / bin_name,
                Path("/usr/bin") / bin_name,
                Path.home() / ".local" / "bin" / bin_name,
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def llama_install_hint() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "brew install llama.cpp"
    if sys_name == "Windows":
        return "winget install ggml.llamacpp  (or download from https://github.com/ggml-org/llama.cpp/releases)"
    return "Download a prebuilt release from https://github.com/ggml-org/llama.cpp/releases (or set OVISOCR_LLAMA_SERVER)"


def ensure_models(
    quant: str = "Q8_0",
    mmproj: str = "F16",
    repo_id: str = GGUF_REPO,
    log: Optional[Callable[[str], None]] = None,
) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    q = quant.upper()
    if q not in MODEL_FILES:
        raise RuntimeErrorWithFix(
            "INVALID_QUANT",
            f"Unsupported quantization '{quant}'. Choose one of: {', '.join(MODEL_FILES)}.",
            "Pass --quant Q8_0 (recommended) or --quant F16",
            exit_code=2,
        )
    m = mmproj.upper()
    if m not in MMPROJ_FILES:
        raise RuntimeErrorWithFix(
            "INVALID_MMPROJ",
            f"Unsupported mmproj '{mmproj}'. Choose one of: {', '.join(MMPROJ_FILES)}.",
            "Pass --mmproj F16 (recommended) or --mmproj BF16",
            exit_code=2,
        )

    model_file = MODEL_FILES[q]
    mmproj_file = MMPROJ_FILES[m]
    if log:
        log(f"Checking cached weights in Hugging Face Hub ({repo_id}: {model_file} + {mmproj_file})...")
    try:
        try:
            model_path = Path(hf_hub_download(repo_id=repo_id, filename=model_file, token=False))
            mmproj_path = Path(hf_hub_download(repo_id=repo_id, filename=mmproj_file, token=False))
        except Exception:
            model_path = Path(hf_hub_download(repo_id=repo_id, filename=model_file))
            mmproj_path = Path(hf_hub_download(repo_id=repo_id, filename=mmproj_file))
    except Exception as exc:
        raise RuntimeErrorWithFix(
            "DOWNLOAD_FAILED",
            f"Failed to download GGUF weights from {repo_id}: {exc}",
            "Check your internet connection and retry: ovisocr-ko download --quant Q8_0",
            exit_code=75,
            transient=True,
        ) from exc
    return model_path, mmproj_path


def pick_free_port(preferred: int = 0) -> int:
    if preferred:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", preferred)) != 0:
                return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class LlamaServerHandle:
    url: str
    proc: Optional[subprocess.Popen] = None
    model_name: str = "OvisOCR3-Ko"

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def wait_for_health(base_url: str, timeout_s: float = 90.0) -> bool:
    deadline = time.time() + timeout_s
    health_url = normalize_server_url(base_url) + "/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8", errors="ignore")
                    if "ok" in body.lower() or resp.status == 200:
                        return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def start_llama_server(
    model_path: Path,
    mmproj_path: Path,
    port: Optional[int] = None,
    ctx_size: int = 16384,
    image_max_tokens: int = 4096,
    gpu_layers: int = 99,
    log: Optional[Callable[[str], None]] = None,
) -> LlamaServerHandle:
    binary = find_llama_server()
    if not binary:
        raise RuntimeErrorWithFix(
            "LLAMA_SERVER_MISSING",
            "Could not find 'llama-server' on PATH.",
            f"Install llama.cpp first: {llama_install_hint()}",
            exit_code=78,
        )

    chosen_port = pick_free_port(port or 0)
    cmd = [
        binary,
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--host", "127.0.0.1",
        "--port", str(chosen_port),
        "-c", str(ctx_size),
        "-ngl", str(gpu_layers),
        "--flash-attn", "on",
        "--jinja",
        "--image-max-tokens", str(image_max_tokens),
    ]
    if log:
        log(f"Starting llama-server on http://127.0.0.1:{chosen_port} ...")

    log_path = cache_dir() / "llama-server.log"
    popen_kwargs: dict = {}
    if platform.system() == "Windows":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
            **popen_kwargs,
        )
    base_url = f"http://127.0.0.1:{chosen_port}"
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if proc.poll() is not None:
            try:
                err_tail = log_path.read_text(encoding="utf-8", errors="ignore")[-600:]
            except Exception:
                err_tail = ""
            raise RuntimeErrorWithFix(
                "LLAMA_SERVER_EXITED",
                f"llama-server exited early (code {proc.returncode}). {err_tail.strip()}",
                "Run 'ovisko doctor' to inspect your llama.cpp version and GPU backend.",
                exit_code=78,
            )
        if wait_for_health(base_url, timeout_s=1.0):
            if log:
                log(f"llama-server ready at {base_url}")
            return LlamaServerHandle(url=base_url, proc=proc, model_name=model_path.stem)
    proc.terminate()
    raise RuntimeErrorWithFix(
        "LLAMA_SERVER_TIMEOUT",
        "Timed out waiting for llama-server to load the model.",
        "Run 'ovisko doctor' or check available RAM/VRAM.",
        exit_code=75,
        transient=True,
    )


def parse_page_range(spec: Optional[str], total_pages: int) -> list[int]:
    if not spec:
        return list(range(1, total_pages + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = max(1, int(a_s)), min(total_pages, int(b_s))
            pages.update(range(a, b + 1))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                pages.add(p)
    return sorted(pages)


def load_input_pages(path: Path, page_spec: Optional[str] = None, dpi: int = 200) -> list[tuple[int, bytes, str]]:
    """Return list of (1-indexed page_num, png_or_jpg_bytes, mime) for an image or PDF."""
    if not path.exists():
        raise RuntimeErrorWithFix(
            "INPUT_NOT_FOUND",
            f"Input file not found: {path}",
            "Verify the file path and try again.",
            exit_code=3,
        )
    ext = path.suffix.lower()
    if ext == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        total = len(pdf)
        selected = parse_page_range(page_spec, total)
        scale = dpi / 72.0
        out: list[tuple[int, bytes, str]] = []
        for pno in selected:
            page = pdf[pno - 1]
            pil_img = page.render(scale=scale).to_pil().convert("RGB")
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            out.append((pno, buf.getvalue(), "image/png"))
        pdf.close()
        return out

    # Image file
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return [(1, buf.getvalue(), "image/png")]


def ocr_image_bytes(
    server_url: str,
    image_bytes: bytes,
    mime: str = "image/png",
    model_name: str = "OvisOCR3-Ko",
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = 8192,
    timeout_s: float = 180.0,
) -> tuple[str, float]:
    t0 = time.time()
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = json.dumps(
        {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "dry_multiplier": 0.6,
            "dry_base": 1.75,
            "dry_allowed_length": 16,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
    ).encode("utf-8")
    endpoint = normalize_server_url(server_url) + "/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeErrorWithFix(
            "INFERENCE_UNREACHABLE",
            f"Could not reach OCR server at {endpoint}: {exc}",
            "Ensure llama-server is running or omit --server-url to auto-start it.",
            exit_code=75,
            transient=True,
        ) from exc
    except Exception as exc:
        raise RuntimeErrorWithFix(
            "INFERENCE_FAILED",
            f"OCR request failed: {exc}",
            "Retry the request or run 'ovisocr-ko doctor'.",
            exit_code=75,
            transient=True,
        ) from exc

    content = data["choices"][0]["message"]["content"] or ""
    return clean_ocr_markdown(content), round(time.time() - t0, 3)


def clean_ocr_markdown(text: str) -> str:
    """Clean blank-form entity repetition artifacts (&nbsp; runs, DRY-interrupted &.. / & >)."""
    import re

    # Strip DRY-interrupted &nbsp; fallbacks like "&......" or "& >"
    text = re.sub(r"&\s*\.{2,}", " ", text)
    text = re.sub(r"&\s+>", " ", text)
    # Collapse excess runs of &nbsp; into a clean double space
    text = re.sub(r"(?:&nbsp;\s*){2,}", "  ", text)
    return text.strip()
