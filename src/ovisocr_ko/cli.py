"""Agent- and human-friendly CLI for OvisOCR3-Ko."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from . import (
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_USAGE,
    GGUF_REPO,
    MMPROJ_FILES,
    MODEL_FILES,
    __version__,
)
from .runtime import (
    LlamaServerHandle,
    RuntimeErrorWithFix,
    config_dir,
    ensure_models,
    find_llama_server,
    llama_install_hint,
    load_input_pages,
    markitdown_config_candidates,
    normalize_server_url,
    ocr_image_bytes,
    start_llama_server,
    wait_for_health,
)
from .web import serve_web_ui


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _emit_error(err: RuntimeErrorWithFix, as_json: bool) -> int:
    if as_json:
        _emit_json(
            {
                "status": "error",
                "error": {
                    "code": err.code,
                    "message": err.message,
                    "fix": err.fix,
                    "transient": err.transient,
                },
            }
        )
    else:
        print(f"Error [{err.code}]: {err.message}", file=sys.stderr)
        print(f"Fix: {err.fix}", file=sys.stderr)
    return err.exit_code


def _log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def cmd_doctor(args: argparse.Namespace) -> int:
    llama_bin = find_llama_server()
    llama_ver: Optional[str] = None
    if llama_bin:
        try:
            res = subprocess.run([llama_bin, "--version"], capture_output=True, text=True, timeout=5)
            llama_ver = (res.stdout or res.stderr).strip().splitlines()[0] if (res.stdout or res.stderr) else None
        except Exception:
            llama_ver = None

    from huggingface_hub import try_to_load_from_cache

    cached: dict[str, Optional[str]] = {}
    for q, fname in MODEL_FILES.items():
        p = try_to_load_from_cache(repo_id=GGUF_REPO, filename=fname)
        cached[q] = str(p) if isinstance(p, str) else None
    for m, fname in MMPROJ_FILES.items():
        p = try_to_load_from_cache(repo_id=GGUF_REPO, filename=fname)
        cached[f"mmproj_{m}"] = str(p) if isinstance(p, str) else None

    warnings: list[str] = []
    if not llama_bin:
        warnings.append(f"llama-server not found. Install via: {llama_install_hint()}")

    data = {
        "version": __version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "llama_server": llama_bin,
        "llama_server_version": llama_ver,
        "gguf_repo": GGUF_REPO,
        "cached_weights": cached,
    }
    if args.json:
        _emit_json({"status": "ok" if llama_bin else "degraded", "data": data, "warnings": warnings})
        return EXIT_OK if llama_bin else EXIT_CONFIG

    print(f"OvisOCR3-Ko v{__version__} ({data['platform']}, Python {data['python']})")
    print(f"  llama-server : {llama_bin or 'NOT FOUND'}")
    if llama_ver:
        print(f"  version      : {llama_ver}")
    for k, v in cached.items():
        print(f"  weight {k:11s}: {'cached' if v else 'not downloaded'}")
    if not llama_bin:
        print(f"\nFix: {llama_install_hint()}", file=sys.stderr)
        return EXIT_CONFIG
    print("\nNext steps:")
    print("  Launch drag-and-drop Web UI : ovisocr-ko serve")
    print("  OCR a single file           : ovisocr-ko ocr page.png")
    return EXIT_OK


def cmd_download(args: argparse.Namespace) -> int:
    q = args.quant.upper()
    m = args.mmproj.upper()
    if q not in MODEL_FILES or m not in MMPROJ_FILES:
        return _emit_error(
            RuntimeErrorWithFix(
                "INVALID_QUANT",
                f"Invalid quant/mmproj ({q}/{m}).",
                "Use --quant Q8_0 (or F16) and --mmproj F16 (or BF16).",
                exit_code=EXIT_USAGE,
            ),
            args.json,
        )
    if args.dry_run:
        plan = {"repo": GGUF_REPO, "files": [MODEL_FILES[q], MMPROJ_FILES[m]]}
        if args.json:
            _emit_json({"status": "ok", "data": {"dry_run": True, **plan}, "warnings": []})
        else:
            print(f"Dry run — would download from {GGUF_REPO}: {', '.join(plan['files'])}")
        return EXIT_OK

    try:
        model_path, mmproj_path = ensure_models(quant=q, mmproj=m, log=lambda s: _log(s, args.quiet))
    except RuntimeErrorWithFix as err:
        return _emit_error(err, args.json)

    data = {"repo": GGUF_REPO, "quant": q, "model_path": str(model_path), "mmproj_path": str(mmproj_path)}
    if args.json:
        _emit_json({"status": "ok", "data": data, "warnings": []})
    else:
        print(f"Downloaded {MODEL_FILES[q]} and {MMPROJ_FILES[m]}")
        print(f"  Model : {model_path}")
        print(f"  MMProj: {mmproj_path}")
        print("\nNext steps:")
        print("  Launch Web UI : ovisocr-ko serve")
        print("  OCR a file    : ovisocr-ko ocr document.pdf -o document.md")
    return EXIT_OK


def cmd_ocr(args: argparse.Namespace) -> int:
    target = Path(args.input)
    try:
        pages = load_input_pages(target, page_spec=args.pages, dpi=args.dpi)
    except RuntimeErrorWithFix as err:
        return _emit_error(err, args.json)

    handle: Optional[LlamaServerHandle] = None
    try:
        if args.server_url:
            server_url = normalize_server_url(args.server_url)
            model_name = "OvisOCR3-Ko"
        else:
            model_path, mmproj_path = ensure_models(
                quant=args.quant, mmproj=args.mmproj, log=lambda s: _log(s, args.quiet)
            )
            handle = start_llama_server(
                model_path=model_path,
                mmproj_path=mmproj_path,
                ctx_size=args.ctx_size,
                image_max_tokens=args.image_max_tokens,
                log=lambda s: _log(s, args.quiet),
            )
            server_url = handle.url
            model_name = handle.model_name

        page_results: list[dict[str, Any]] = []
        for idx, (pno, img_bytes, mime) in enumerate(pages, 1):
            _log(f"OCR page {pno} ({idx}/{len(pages)})...", args.quiet)
            md, elapsed = ocr_image_bytes(
                server_url=server_url,
                image_bytes=img_bytes,
                mime=mime,
                model_name=model_name,
                max_tokens=args.max_tokens,
            )
            page_results.append({"page": pno, "markdown": md, "elapsed_s": elapsed})
    except RuntimeErrorWithFix as err:
        return _emit_error(err, args.json)
    finally:
        if handle is not None:
            handle.stop()

    combined_md = "\n\n---\n\n".join(r["markdown"] for r in page_results)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(combined_md, encoding="utf-8")
        _log(f"Wrote {len(page_results)} page(s) to {out_path}", args.quiet)

    if args.json:
        _emit_json(
            {
                "status": "ok",
                "data": {
                    "input": str(target),
                    "output": args.output,
                    "page_count": len(page_results),
                    "total_elapsed_s": round(sum(r["elapsed_s"] for r in page_results), 3),
                    "pages": page_results,
                },
                "warnings": [],
            }
        )
    elif not args.output:
        sys.stdout.write(combined_md + "\n")
    return EXIT_OK


def cmd_serve(args: argparse.Namespace) -> int:
    if args.dry_run:
        plan = {
            "host": args.host,
            "port": args.port,
            "quant": args.quant.upper(),
            "mmproj": args.mmproj.upper(),
            "server_url": args.server_url or "auto (local llama-server)",
        }
        if args.json:
            _emit_json({"status": "ok", "data": {"dry_run": True, **plan}, "warnings": []})
        else:
            print(f"Dry run — would start OvisOCR3-Ko Web UI on http://{args.host}:{args.port} ({plan['quant']})")
        return EXIT_OK

    handle: Optional[LlamaServerHandle] = None
    try:
        if args.server_url:
            llama_url = normalize_server_url(args.server_url)
            if not wait_for_health(llama_url, timeout_s=5.0):
                raise RuntimeErrorWithFix(
                    "SERVER_UNREACHABLE",
                    f"No healthy llama-server at {llama_url}.",
                    "Start llama-server first or omit --server-url to let ovisko manage it.",
                    exit_code=75,
                    transient=True,
                )
            model_name = "OvisOCR3-Ko"
        else:
            model_path, mmproj_path = ensure_models(
                quant=args.quant, mmproj=args.mmproj, log=lambda s: _log(s, args.quiet)
            )
            handle = start_llama_server(
                model_path=model_path,
                mmproj_path=mmproj_path,
                ctx_size=args.ctx_size,
                image_max_tokens=args.image_max_tokens,
                log=lambda s: _log(s, args.quiet),
            )
            llama_url = handle.url
            model_name = handle.model_name

        serve_web_ui(
            llama_url=llama_url,
            model_name=model_name,
            quant=args.quant.upper(),
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
        )
    except RuntimeErrorWithFix as err:
        return _emit_error(err, args.json)
    finally:
        if handle is not None:
            handle.stop()
    return EXIT_OK


def _markitdown_pkg_spec() -> str:
    """Return local repo path when running from a source checkout, else the GitHub repo URL."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        pyproject = repo_root / "pyproject.toml"
        if pyproject.is_file() and 'name = "ovisocr-ko"' in pyproject.read_text(encoding="utf-8"):
            return str(repo_root)
    except Exception:
        pass
    return "git+https://github.com/avinist/OvisOCR-Ko"


def cmd_setup_markitdown(args: argparse.Namespace) -> int:
    import shutil

    cfg_dir = config_dir()
    cfg_file = cfg_dir / "markitdown.json"
    raw_url = args.server_url or "http://127.0.0.1:7860/v1"
    endpoint = normalize_server_url(raw_url) + "/v1"

    if args.uninstall:
        if args.dry_run:
            msg = {"dry_run": True, "action": "uninstall", "config": str(cfg_file)}
            if args.json:
                _emit_json({"status": "ok", "data": msg, "warnings": []})
            else:
                print(f"Dry run — would remove {cfg_file}")
            return EXIT_OK
        for cand in markitdown_config_candidates():
            if cand.exists():
                cand.unlink()
        if args.json:
            _emit_json({"status": "ok", "data": {"configured": False, "config": str(cfg_file)}, "warnings": []})
        else:
            print("Removed OvisOCR3-Ko MarkItDown backend configuration.")
        return EXIT_OK

    pkg_spec = _markitdown_pkg_spec()
    uv_bin = shutil.which("uv")
    pip_bin = shutil.which("pip3") or shutil.which("pip")
    in_venv = sys.prefix != sys.base_prefix
    if uv_bin:
        install_cmd: Optional[list[str]] = ["uv", "tool", "install", "--force", "--with", pkg_spec, "markitdown"]
    elif pip_bin:
        install_cmd = [pip_bin, "install", *([] if in_venv else ["--user"]), "markitdown", pkg_spec]
    else:
        install_cmd = None
    if args.dry_run:
        plan = {"dry_run": True, "endpoint": endpoint, "config": str(cfg_file), "install_cmd": install_cmd}
        if args.json:
            _emit_json({"status": "ok", "data": plan, "warnings": []})
        else:
            print(f"Dry run — would configure {cfg_file} (endpoint={endpoint}) and run: {' '.join(install_cmd or [])}")
        return EXIT_OK

    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps({"enabled": True, "endpoint": endpoint, "model": "OvisOCR3-Ko"}, indent=2) + "\n",
        encoding="utf-8",
    )
    installed = False
    warnings: list[str] = []
    if install_cmd and not args.config_only:
        res = subprocess.run(install_cmd, capture_output=True, text=True)
        installed = res.returncode == 0
        if not installed:
            err_tail = (res.stderr or res.stdout or "").strip().splitlines()[-3:]
            warnings.append(f"Plugin install command failed: {' | '.join(err_tail)}")

    data = {
        "configured": True,
        "endpoint": endpoint,
        "config": str(cfg_file),
        "plugin_installed": installed,
    }
    if args.json:
        _emit_json({"status": "ok", "data": data, "warnings": warnings})
    else:
        print(f"Configured OvisOCR3-Ko as MarkItDown backend ({endpoint})")
        print(f"  Config : {cfg_file}")
        print(f"  Plugin : {'installed' if installed else 'config saved (install via uv/pip for --use-plugins)'}")
        for w in warnings:
            print(f"  Warning: {w}", file=sys.stderr)
        print("\nNext steps:")
        print("  CLI   : markitdown --use-plugins scan.pdf")
        print(f"  Python: OpenAI(base_url='{endpoint}', api_key='local') -> MarkItDown(llm_client=client, llm_model='OvisOCR3-Ko')")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    examples = (
        "Examples:\n"
        "  ovisko serve                         Launch local drag-and-drop Web UI (auto-downloads Q8_0)\n"
        "  ovisko ocr scan.pdf -o scan.md       OCR a PDF to Markdown\n"
        "  ovisko ocr page.png --json           OCR an image with structured JSON output\n"
        "  ovisko doctor                        Check llama-server and cached GGUF weights\n"
        "  ovisko setup-markitdown              Register as a local Microsoft MarkItDown backend\n"
    )
    parser = argparse.ArgumentParser(
        prog="ovisocr-ko",
        description="Local single-pass Korean OCR CLI & drag-and-drop Web UI (OvisOCR3-Ko 0.86B GGUF).",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"ovisocr-ko {__version__}")
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Start local drag-and-drop Web UI + managed llama-server")
    p_serve.add_argument("--host", default=os.environ.get("OVISOCR_HOST", "127.0.0.1"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("OVISOCR_PORT", "7860")))
    p_serve.add_argument("--quant", default=os.environ.get("OVISOCR_QUANT", "Q8_0"), choices=["Q8_0", "F16"])
    p_serve.add_argument("--mmproj", default="F16", choices=["F16", "BF16"])
    p_serve.add_argument("--ctx-size", type=int, default=16384)
    p_serve.add_argument("--image-max-tokens", type=int, default=4096)
    p_serve.add_argument("--server-url", default=os.environ.get("OVISOCR_SERVER_URL"))
    p_serve.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    p_serve.add_argument("--dry-run", action="store_true")
    p_serve.add_argument("--json", action="store_true")
    p_serve.add_argument("-q", "--quiet", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    # ocr
    p_ocr = sub.add_parser("ocr", help="Run OCR on an image or PDF and print Markdown (or JSON)")
    p_ocr.add_argument("input", help="Path to image (PNG/JPG/WebP) or PDF file")
    p_ocr.add_argument("-o", "--output", help="Write Markdown output to file instead of stdout")
    p_ocr.add_argument("--pages", help="PDF page range, e.g. '1-3,5'")
    p_ocr.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default: 200)")
    p_ocr.add_argument("--quant", default=os.environ.get("OVISOCR_QUANT", "Q8_0"), choices=["Q8_0", "F16"])
    p_ocr.add_argument("--mmproj", default="F16", choices=["F16", "BF16"])
    p_ocr.add_argument("--ctx-size", type=int, default=16384)
    p_ocr.add_argument("--image-max-tokens", type=int, default=4096)
    p_ocr.add_argument("--max-tokens", type=int, default=8192)
    p_ocr.add_argument("--server-url", default=os.environ.get("OVISOCR_SERVER_URL"))
    p_ocr.add_argument("--json", action="store_true", help="Emit structured JSON envelope to stdout")
    p_ocr.add_argument("-q", "--quiet", action="store_true", help="Suppress stderr progress")
    p_ocr.set_defaults(func=cmd_ocr)

    # download
    p_dl = sub.add_parser("download", help="Pre-download GGUF weights from Hugging Face Hub")
    p_dl.add_argument("--quant", default="Q8_0", choices=["Q8_0", "F16"])
    p_dl.add_argument("--mmproj", default="F16", choices=["F16", "BF16"])
    p_dl.add_argument("--dry-run", action="store_true")
    p_dl.add_argument("--json", action="store_true")
    p_dl.add_argument("-q", "--quiet", action="store_true")
    p_dl.set_defaults(func=cmd_download)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check llama-server installation and cached GGUF weights")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    # setup-markitdown
    p_md = sub.add_parser("setup-markitdown", help="Register OvisOCR3-Ko as a backend for Microsoft MarkItDown")
    p_md.add_argument("--server-url", default=os.environ.get("OVISOCR_SERVER_URL"))
    p_md.add_argument("--config-only", action="store_true", help="Write config without invoking pip/uv")
    p_md.add_argument("--uninstall", action="store_true", help="Remove MarkItDown backend registration")
    p_md.add_argument("--dry-run", action="store_true")
    p_md.add_argument("--json", action="store_true")
    p_md.set_defaults(func=cmd_setup_markitdown)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        if sys.stdin.isatty() and sys.stdout.isatty():
            argv = ["serve"]
        else:
            parser.print_help()
            sys.exit(EXIT_OK)
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(EXIT_USAGE)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
