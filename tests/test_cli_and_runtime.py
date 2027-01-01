"""Cross-platform unit tests for ovisocr-ko CLI, runtime, and MarkItDown plugin."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from ovisocr_ko import cli, markitdown_plugin, runtime


def test_normalize_server_url() -> None:
    assert runtime.normalize_server_url("http://127.0.0.1:7861") == "http://127.0.0.1:7861"
    assert runtime.normalize_server_url("http://127.0.0.1:7861/") == "http://127.0.0.1:7861"
    assert runtime.normalize_server_url("http://127.0.0.1:7861/v1") == "http://127.0.0.1:7861"
    assert runtime.normalize_server_url("http://127.0.0.1:7861/v1/") == "http://127.0.0.1:7861"
    assert runtime.normalize_server_url("  http://localhost:8080/V1/  ") == "http://localhost:8080"


def test_clean_ocr_markdown() -> None:
    raw = "1. 일반관리비 금 칠만 &...... 원정(₩70,000) & > 2. 전기료&nbsp;&nbsp;&nbsp;&nbsp;원정"
    cleaned = runtime.clean_ocr_markdown(raw)
    assert "&......" not in cleaned
    assert "& >" not in cleaned
    assert "&nbsp;&nbsp;" not in cleaned
    assert "일반관리비" in cleaned
    assert "원정(₩70,000)" in cleaned
    assert runtime.clean_ocr_markdown("단일&nbsp;공백 유지") == "단일&nbsp;공백 유지"


def test_parse_page_range() -> None:
    assert runtime.parse_page_range(None, 4) == [1, 2, 3, 4]
    assert runtime.parse_page_range("1-2,4", 5) == [1, 2, 4]
    assert runtime.parse_page_range("0-10", 3) == [1, 2, 3]


@pytest.mark.parametrize(
    ("os_name", "expected_part"),
    [
        ("Darwin", ("Library", "Application Support", "ovisocr-ko")),
        ("Windows", ("ovisocr-ko",)),
        ("Linux", (".config", "ovisocr-ko")),
    ],
)
def test_config_dir_matches_platform(monkeypatch: pytest.MonkeyPatch, os_name: str, expected_part: tuple[str, ...]) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(runtime.platform, "system", lambda: os_name)
    if os_name == "Windows":
        monkeypatch.setenv("APPDATA", str(Path("/tmp/appdata")))
    p = runtime.config_dir()
    for part in expected_part:
        assert part in p.parts


def test_markitdown_setup_and_plugin_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("OVISOCR_SERVER_URL", raising=False)

    parser = cli.build_parser()
    args = parser.parse_args(
        ["setup-markitdown", "--server-url", "http://127.0.0.1:7861/v1", "--config-only", "--json"]
    )
    rc = args.func(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["data"]["endpoint"] == "http://127.0.0.1:7861/v1"

    cfg_path = tmp_path / "ovisocr-ko" / "markitdown.json"
    assert cfg_path.is_file()
    endpoints = markitdown_plugin._configured_endpoints()
    assert endpoints == ["http://127.0.0.1:7861"]

    # Verify uninstall cleans up
    args_un = parser.parse_args(["setup-markitdown", "--uninstall", "--json"])
    assert args_un.func(args_un) == 0
    assert not cfg_path.exists()


def test_markitdown_plugin_reuses_single_server_for_multipage() -> None:
    fake_handle = mock.MagicMock()
    fake_handle.url = "http://127.0.0.1:19999"

    with (
        mock.patch.object(markitdown_plugin, "_find_running_server", return_value=None),
        mock.patch.object(markitdown_plugin, "ensure_models", return_value=(Path("m.gguf"), Path("p.gguf"))),
        mock.patch.object(markitdown_plugin, "start_llama_server", return_value=fake_handle) as start_mock,
        mock.patch.object(markitdown_plugin, "ocr_image_bytes", side_effect=[("p1", 0.5), ("p2", 0.6)]) as ocr_mock,
    ):
        res = markitdown_plugin._ocr_pages_via_backend([(b"img1", "image/png"), (b"img2", "image/png")])

    assert res == ["p1", "p2"]
    assert start_mock.call_count == 1
    assert ocr_mock.call_count == 2
    fake_handle.stop.assert_called_once()


def test_cli_dry_run_commands_json(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()
    for argv in (
        ["download", "--dry-run", "--json"],
        ["serve", "--dry-run", "--json"],
        ["setup-markitdown", "--dry-run", "--json"],
    ):
        args = parser.parse_args(argv)
        assert args.func(args) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "ok"
        assert out["data"]["dry_run"] is True
        if argv[0] == "setup-markitdown" and out["data"]["install_cmd"]:
            # Must not reference unpublished bare 'ovisocr-ko' on PyPI
            assert "ovisocr-ko" not in out["data"]["install_cmd"]


def test_find_llama_server_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("OVISOCR_LLAMA_SERVER", str(fake_bin))
    assert runtime.find_llama_server() == str(fake_bin)
