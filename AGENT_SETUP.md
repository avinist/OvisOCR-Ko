# AI Agent Setup Prompt — OvisKo Desktop App

Copy and paste the prompt below into your AI coding agent (Claude Code, Codex, Cursor, Windsurf, Antigravity, etc.) to automatically install, build, and verify the **OvisKo** local Korean OCR desktop app (and optional Microsoft MarkItDown backend) on **macOS, Windows, or Linux**.

---

```markdown
Set up and verify the **OvisKo** local Korean OCR desktop app (powered by `avinist/OvisOCR3-Ko-GGUF`, 0.86B, 100% offline) on this machine. Follow these steps in order and stop to ask only if an elevated/sudo install is required:

1. **Detect OS & Check Prerequisites**
   - Identify OS and CPU architecture (`macOS arm64/x64`, `Windows x64`, or `Linux x64`).
   - Check if `llama-server` (`llama.cpp`), `rustc`/`cargo`, and `node`/`npx` are installed.

2. **Install `llama.cpp` (`llama-server`) if Missing**
   - **macOS:** `brew install llama.cpp`
   - **Windows:** `winget install ggml.llamacpp` (or download a prebuilt `b*` Windows CUDA/Vulkan/CPU zip from https://github.com/ggml-org/llama.cpp/releases and add `llama-server.exe` to PATH or set `OVISOCR_LLAMA_SERVER`).
   - **Linux:** Download a prebuilt `b*` release tarball (e.g. `llama-b*-bin-ubuntu-x64.tar.gz` or CUDA/Vulkan variant) from https://github.com/ggml-org/llama.cpp/releases (or install via distro package manager) so `llama-server` is on PATH or set `OVISOCR_LLAMA_SERVER`.
   - Verify `llama-server --version` succeeds.

3. **Install Build Toolchain (only if building from source instead of using a GitHub Release installer)**
   - If `cargo` is missing, install Rust via `rustup` (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal` on macOS/Linux, or https://rustup.rs on Windows).
   - On **Ubuntu/Debian Linux**, ensure Tauri v2 system libraries are installed:
     `sudo apt-get update && sudo apt-get install -y libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev patchelf`

4. **Pre-download the GGUF Weights (Public, No Token Needed)**
   - Download `OvisOCR3-Ko-Q8_0.gguf` (~1.1 GB) and `mmproj-OvisOCR3-Ko-F16.gguf` (~196 MB) from https://huggingface.co/avinist/OvisOCR3-Ko-GGUF into either the Hugging Face Hub cache (`~/.cache/huggingface/hub/models--avinist--OvisOCR3-Ko-GGUF/snapshots/...`) or the OvisKo cache directory (`~/Library/Caches/ovisocr-ko` on macOS, `%LOCALAPPDATA%\ovisocr-ko` on Windows, `~/.cache/ovisocr-ko` on Linux).
   - Note: Use unauthenticated/public downloads (`token=False` or plain `curl -L`) so an expired local HF token does not cause a 401 error.

5. **Build & Launch OvisKo Desktop App**
   - From this repository's `apps/desktop` directory, run:
     - **macOS:** `npx --yes @tauri-apps/cli@2 build --bundles app` → then launch `src-tauri/target/release/bundle/macos/OvisKo.app` (and optionally copy it to `/Applications/OvisKo.app`).
     - **Windows:** `npx --yes @tauri-apps/cli@2 build` → install/run from `src-tauri/target/release/bundle/nsis/` or `msi/`.
     - **Linux:** `npx --yes @tauri-apps/cli@2 build` → run the `.AppImage` or install `.deb` from `src-tauri/target/release/bundle/`.

6. **Verify Local Backend Health**
   - Wait a few seconds after launching OvisKo, then verify `curl -sf http://127.0.0.1:7861/health` returns `ok`.
   - Confirm `llama-server` was started with `--image-max-tokens 4096` and `-ngl 99` (GPU offload on Metal/CUDA/Vulkan).

7. **(Optional) Enable Microsoft MarkItDown Backend Integration**
   - If I use Microsoft `markitdown`, install the `ovisocr-ko` plugin into the same environment (`uv tool install --force --with . markitdown` from repo root, or `pip install -e . markitdown`) and run `ovisko setup-markitdown --server-url http://127.0.0.1:7861/v1`.
   - Verify with a quick `MarkItDown(enable_plugins=True).convert(<sample_image>)` smoke test.

8. **Report Back**
   - Summarize: installed app path, `llama-server` version & GPU backend, `http://127.0.0.1:7861/v1` status, and how to use drag-and-drop, `Cmd/Ctrl+V` paste, and the `Cmd/Ctrl+Shift+O` screen-capture hotkey.
```
