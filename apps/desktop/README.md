# OvisKo Desktop App (Tauri v2)

Cross-platform desktop & menu-bar/system-tray Korean OCR app (`.dmg`, `.msi`, `.AppImage`, `.deb`) powered locally by `avinist/OvisOCR3-Ko-GGUF` and `llama-server`.

> **Using an AI coding agent?** Copy and paste [`AGENT_SETUP.md`](../../AGENT_SETUP.md) into Claude Code, Codex, Cursor, or Antigravity to install, build, and verify OvisKo automatically.

## Features

- **Drag-and-drop** PDF/PNG/JPG/WebP or **paste (`Cmd/Ctrl+V`)** screenshots
- **Menu bar / System tray** icon with global hotkey **`Cmd/Ctrl+Shift+O`** to snip any screen region and copy OCR'd Markdown directly to your clipboard
- **Automatic first-launch download** of `OvisOCR3-Ko-Q8_0.gguf` (`1.1 GB`) + `mmproj-OvisOCR3-Ko-F16.gguf` (`196 MB`) from Hugging Face Hub
- **100% offline & private** — runs locally on Metal (macOS), CUDA/Vulkan (Windows/Linux), or CPU

## Local Development

1. Install [Rust](https://rustup.rs) and `llama.cpp` (`brew install llama.cpp` on macOS, `winget install ggml.llamacpp` on Windows, or a prebuilt `b*` release tarball on Linux).
2. On Ubuntu/Debian Linux, install Tauri v2 system libraries:
   ```bash
   sudo apt-get update && sudo apt-get install -y libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev patchelf
   ```
3. Run in dev mode or build a native installer (using `npx` or `cargo tauri`):
   ```bash
   cd apps/desktop
   npx --yes @tauri-apps/cli@2 dev
   npx --yes @tauri-apps/cli@2 build
   ```

Automated `.dmg`, `.msi`, `.AppImage`, and `.deb` builds are configured in [`.github/workflows/release-desktop.yml`](../../.github/workflows/release-desktop.yml) on every `v*` tag push.
