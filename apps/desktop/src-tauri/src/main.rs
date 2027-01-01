#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use base64::Engine;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Instant;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

const GGUF_REPO_BASE: &str = "https://huggingface.co/avinist/OvisOCR3-Ko-GGUF/resolve/main";
const GITHUB_PKG_SPEC: &str = "git+https://github.com/avinist/OvisOCR-Ko";
const MODEL_FILE: &str = "OvisOCR3-Ko-Q8_0.gguf";
const MMPROJ_FILE: &str = "mmproj-OvisOCR3-Ko-F16.gguf";

fn new_bg_command<S: AsRef<OsStr>>(program: S) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn kill_llama_child(app: &AppHandle) {
    let st = app.state::<LlamaState>();
    let mut guard = st.child.lock().unwrap();
    if let Some(ref mut c) = *guard {
        let _ = c.kill();
        let _ = c.wait();
    }
    *guard = None;
    *st.port.lock().unwrap() = None;
}
const OCR_PROMPT: &str = "\nExtract all readable content from the image in natural human reading order and output the result as a single Markdown document. For charts or images, represent them using an HTML image tag: <img src=\"images/bbox_{left}_{top}_{right}_{bottom}.jpg\" />, where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing.";

struct LlamaState {
    port: Mutex<Option<u16>>,
    child: Mutex<Option<Child>>,
    status: Mutex<String>,
}

#[derive(Serialize, Clone)]
struct StatusPayload {
    status: String,
    port: Option<u16>,
    quant: String,
}

#[derive(Serialize)]
struct OcrResponse {
    markdown: String,
    elapsed_s: f64,
}

#[derive(Serialize, Clone)]
struct DownloadProgress {
    file: String,
    downloaded: u64,
    total: u64,
}

fn cache_dir() -> PathBuf {
    let base = dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("ovisocr-ko");
    let _ = std::fs::create_dir_all(&base);
    base
}

fn find_llama_server() -> Option<PathBuf> {
    if let Ok(env_bin) = std::env::var("OVISOCR_LLAMA_SERVER") {
        let p = PathBuf::from(env_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    let bin_name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let mut candidates = vec![cache_dir().join("bin").join(bin_name)];
    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local_app)
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Links")
                    .join(bin_name),
            );
        }
        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join("scoop").join("shims").join(bin_name));
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        candidates.push(PathBuf::from("/opt/homebrew/bin").join(bin_name));
        candidates.push(PathBuf::from("/usr/local/bin").join(bin_name));
        candidates.push(PathBuf::from("/usr/bin").join(bin_name));
        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join(".local").join("bin").join(bin_name));
        }
    }
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    // Fall back to PATH lookup
    let which_cmd = if cfg!(windows) { "where" } else { "which" };
    if let Ok(out) = new_bg_command(which_cmd).arg(bin_name).output() {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            if !line.is_empty() {
                return Some(PathBuf::from(line));
            }
        }
    }
    None
}

fn pick_free_port() -> u16 {
    let preferred: u16 = std::env::var("OVISOCR_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7861);
    if TcpListener::bind(("127.0.0.1", preferred)).is_ok() {
        return preferred;
    }
    TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
        .unwrap_or(18080)
}

async fn download_if_missing(app: &AppHandle, filename: &str) -> Result<PathBuf, String> {
    let dest = cache_dir().join(filename);
    if dest.is_file() && dest.metadata().map(|m| m.len() > 10_000_000).unwrap_or(false) {
        return Ok(dest);
    }
    // Reuse Hugging Face Hub cache if already downloaded via CLI / llama-server
    let mut hf_hub_roots: Vec<PathBuf> = Vec::new();
    if let Ok(hub_cache) = std::env::var("HUGGINGFACE_HUB_CACHE") {
        hf_hub_roots.push(PathBuf::from(hub_cache));
    }
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        hf_hub_roots.push(PathBuf::from(hf_home).join("hub"));
    }
    if let Some(home) = dirs::home_dir() {
        hf_hub_roots.push(home.join(".cache").join("huggingface").join("hub"));
    }
    for root in hf_hub_roots {
        let hf_snaps = root.join("models--avinist--OvisOCR3-Ko-GGUF").join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&hf_snaps) {
            for entry in entries.flatten() {
                let cand = entry.path().join(filename);
                if cand.is_file() && cand.metadata().map(|m| m.len() > 10_000_000).unwrap_or(false) {
                    return Ok(cand);
                }
            }
        }
    }
    let tmp = cache_dir().join(format!("{filename}.part"));
    let url = format!("{GGUF_REPO_BASE}/{filename}");
    let client = reqwest::Client::new();
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Download failed for {filename}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {} downloading {filename}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut file = tokio::fs::File::create(&tmp)
        .await
        .map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now();
    while let Some(chunk) = stream.next().await {
        let data = chunk.map_err(|e| format!("Stream error: {e}"))?;
        tokio::io::AsyncWriteExt::write_all(&mut file, &data)
            .await
            .map_err(|e| format!("Write error: {e}"))?;
        downloaded += data.len() as u64;
        if last_emit.elapsed().as_millis() >= 250 || downloaded == total {
            let _ = app.emit(
                "download-progress",
                DownloadProgress {
                    file: filename.to_string(),
                    downloaded,
                    total,
                },
            );
            last_emit = Instant::now();
        }
    }
    tokio::fs::rename(&tmp, &dest)
        .await
        .map_err(|e| format!("Rename error: {e}"))?;
    Ok(dest)
}

async fn ensure_backend_ready(app: AppHandle) -> Result<u16, String> {
    let should_wait = {
        let state = app.state::<LlamaState>();
        if let Some(p) = *state.port.lock().unwrap() {
            return Ok(p);
        }
        let mut st = state.status.lock().unwrap();
        if *st == "downloading" || *st == "starting" {
            true
        } else {
            *st = "downloading".to_string();
            false
        }
    };

    if should_wait {
        for _ in 0..450 {
            {
                let state = app.state::<LlamaState>();
                if let Some(p) = *state.port.lock().unwrap() {
                    return Ok(p);
                }
                let st = state.status.lock().unwrap().clone();
                if let Some(err) = st.strip_prefix("error:") {
                    return Err(err.to_string());
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        }
        return Err("Timed out waiting for llama-server initialization.".into());
    }

    let res = boot_backend(&app).await;
    if let Err(ref e) = res {
        let state = app.state::<LlamaState>();
        *state.status.lock().unwrap() = format!("error:{e}");
        let _ = app.emit(
            "backend-status",
            StatusPayload {
                status: format!("error:{e}"),
                port: None,
                quant: "Q8_0".into(),
            },
        );
    }
    res
}

async fn boot_backend(app: &AppHandle) -> Result<u16, String> {
    let llama_bin = find_llama_server().ok_or_else(|| {
        "llama-server not found. Install llama.cpp (macOS: brew install llama.cpp, Windows: winget install ggml.llamacpp) or set OVISOCR_LLAMA_SERVER.".to_string()
    })?;

    let _ = app.emit(
        "backend-status",
        StatusPayload {
            status: "downloading".into(),
            port: None,
            quant: "Q8_0".into(),
        },
    );
    let model_path = download_if_missing(app, MODEL_FILE).await?;
    let mmproj_path = download_if_missing(app, MMPROJ_FILE).await?;

    {
        let state = app.state::<LlamaState>();
        *state.status.lock().unwrap() = "starting".to_string();
    }
    let _ = app.emit(
        "backend-status",
        StatusPayload {
            status: "starting".into(),
            port: None,
            quant: "Q8_0".into(),
        },
    );
    let port = pick_free_port();
    let log_path = cache_dir().join("llama-server.log");
    let stderr_cfg = std::fs::File::create(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let child = new_bg_command(&llama_bin)
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "--mmproj",
            mmproj_path.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-c",
            "16384",
            "-ngl",
            "99",
            "--flash-attn",
            "on",
            "--jinja",
            "--image-max-tokens",
            "4096",
        ])
        .stdout(Stdio::null())
        .stderr(stderr_cfg)
        .spawn()
        .map_err(|e| format!("Failed to spawn llama-server: {e}"))?;

    {
        let state = app.state::<LlamaState>();
        *state.child.lock().unwrap() = Some(child);
    }

    let health_url = format!("http://127.0.0.1:{port}/health");
    let client = reqwest::Client::new();
    for _ in 0..180 {
        {
            let state = app.state::<LlamaState>();
            let mut guard = state.child.lock().unwrap();
            if let Some(ref mut c) = *guard {
                if let Ok(Some(exit_status)) = c.try_wait() {
                    let tail = std::fs::read_to_string(&log_path)
                        .ok()
                        .map(|s| {
                            let n = s.len().saturating_sub(400);
                            s[n..].trim().to_string()
                        })
                        .unwrap_or_default();
                    *guard = None;
                    return Err(format!("llama-server exited ({exit_status}). {tail}"));
                }
            }
        }
        if let Ok(r) = client.get(&health_url).send().await {
            if r.status().is_success() {
                let state = app.state::<LlamaState>();
                *state.port.lock().unwrap() = Some(port);
                *state.status.lock().unwrap() = "ready".to_string();
                let _ = app.emit(
                    "backend-status",
                    StatusPayload {
                        status: "ready".into(),
                        port: Some(port),
                        quant: "Q8_0".into(),
                    },
                );
                return Ok(port);
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
    }
    kill_llama_child(app);
    Err("Timed out waiting for llama-server to become ready.".into())
}

#[derive(Serialize)]
struct MarkItDownStatus {
    configured: bool,
    endpoint: String,
    tool: Option<String>,
    detail: String,
}

fn markitdown_config_path() -> PathBuf {
    let dir = dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("ovisocr-ko");
    let _ = std::fs::create_dir_all(&dir);
    dir.join("markitdown.json")
}

fn find_pkg_tool() -> Option<&'static str> {
    let which_cmd = if cfg!(windows) { "where" } else { "which" };
    for tool in ["uv", "pip3", "pip"] {
        if let Ok(out) = new_bg_command(which_cmd).arg(tool).output() {
            if out.status.success() {
                return Some(tool);
            }
        }
    }
    None
}

#[tauri::command]
async fn get_markitdown_status(state: State<'_, LlamaState>) -> Result<MarkItDownStatus, String> {
    let port = (*state.port.lock().unwrap()).unwrap_or(7861);
    let endpoint = format!("http://127.0.0.1:{port}/v1");
    let cfg = markitdown_config_path();
    let configured = cfg.is_file()
        && std::fs::read_to_string(&cfg)
            .map(|s| s.contains("\"enabled\": true") || s.contains("\"enabled\":true"))
            .unwrap_or(false);
    let tool = find_pkg_tool().map(|s| s.to_string());
    let detail = if configured {
        "Registered as MarkItDown plugin & local OpenAI endpoint".into()
    } else if tool.is_some() {
        "Ready to register automatically".into()
    } else {
        "Use the local OpenAI endpoint directly, or install uv/pip to register the plugin".into()
    };
    Ok(MarkItDownStatus {
        configured,
        endpoint,
        tool,
        detail,
    })
}

#[tauri::command]
async fn setup_markitdown(
    enable: bool,
    state: State<'_, LlamaState>,
) -> Result<MarkItDownStatus, String> {
    let port = (*state.port.lock().unwrap()).unwrap_or(7861);
    let endpoint = format!("http://127.0.0.1:{port}/v1");
    let tool = find_pkg_tool();

    if enable {
        if let Some(t) = tool {
            let status = if t == "uv" {
                new_bg_command("uv")
                    .args(["tool", "install", "--force", "--with", GITHUB_PKG_SPEC, "markitdown"])
                    .status()
            } else {
                new_bg_command(t)
                    .args(["install", "--user", "markitdown", GITHUB_PKG_SPEC])
                    .status()
            };
            if let Ok(st) = status {
                if !st.success() {
                    // Still save local endpoint config so MarkItDown(llm_client=...) works immediately
                    let _ = std::fs::write(
                        markitdown_config_path(),
                        serde_json::json!({ "enabled": true, "endpoint": endpoint, "model": "OvisOCR3-Ko" }).to_string(),
                    );
                    return Ok(MarkItDownStatus {
                        configured: true,
                        endpoint,
                        tool: Some(t.to_string()),
                        detail: "Local endpoint enabled (install plugin via uv/pip when using --use-plugins)".into(),
                    });
                }
            }
        }
        let _ = std::fs::write(
            markitdown_config_path(),
            serde_json::json!({ "enabled": true, "endpoint": endpoint, "model": "OvisOCR3-Ko" }).to_string(),
        );
        Ok(MarkItDownStatus {
            configured: true,
            endpoint,
            tool: tool.map(|s| s.to_string()),
            detail: "OvisOCR3-Ko is now set as your local MarkItDown backend".into(),
        })
    } else {
        let _ = std::fs::remove_file(markitdown_config_path());
        Ok(MarkItDownStatus {
            configured: false,
            endpoint,
            tool: tool.map(|s| s.to_string()),
            detail: "MarkItDown auto-backend disabled".into(),
        })
    }
}

#[tauri::command]
async fn get_status(app: AppHandle, state: State<'_, LlamaState>) -> Result<StatusPayload, String> {
    let status = state.status.lock().unwrap().clone();
    let port = *state.port.lock().unwrap();
    if port.is_none() && status == "idle" {
        let app_clone = app.clone();
        tauri::async_runtime::spawn(async move {
            let _ = ensure_backend_ready(app_clone).await;
        });
    }
    Ok(StatusPayload {
        status,
        port,
        quant: "Q8_0".into(),
    })
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMsg,
}
#[derive(Deserialize)]
struct ChatMsg {
    content: Option<String>,
}
#[derive(Deserialize)]
struct ChatResp {
    choices: Vec<ChatChoice>,
}

#[tauri::command]
async fn ocr_image(app: AppHandle, image_b64: String, mime: String) -> Result<OcrResponse, String> {
    let port = ensure_backend_ready(app).await?;
    let t0 = Instant::now();
    let client = reqwest::Client::new();
    let body = serde_json::json!({
        "model": "OvisOCR3-Ko-Q8_0",
        "temperature": 0.0,
        "max_tokens": 8192,
        "dry_multiplier": 0.6,
        "dry_base": 1.75,
        "dry_allowed_length": 16,
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{image_b64}") } },
                { "type": "text", "text": OCR_PROMPT }
            ]
        }]
    });
    let resp = client
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Inference request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("llama-server returned HTTP {}", resp.status()));
    }
    let parsed: ChatResp = resp
        .json()
        .await
        .map_err(|e| format!("Invalid inference response: {e}"))?;
    let raw_markdown = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .unwrap_or_default();
    let markdown = clean_ocr_markdown(&raw_markdown);
    Ok(OcrResponse {
        markdown,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

fn clean_ocr_markdown(input: &str) -> String {
    // 1. Strip DRY-interrupted &nbsp; fallbacks ("&......" or "& >")
    let mut s = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            // Check for "&" followed by optional spaces and ".."
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            if j + 1 < bytes.len() && bytes[j] == b'.' && bytes[j + 1] == b'.' {
                while j < bytes.len() && bytes[j] == b'.' {
                    j += 1;
                }
                s.push(' ');
                i = j;
                continue;
            }
            // Check for "&" followed by >=1 space and ">"
            if j > i + 1 && j < bytes.len() && bytes[j] == b'>' {
                s.push(' ');
                i = j + 1;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        s.push(ch);
        i += ch.len_utf8();
    }
    // 2. Collapse runs of 2+ "&nbsp;" into a clean double space
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(pos) = rest.find("&nbsp;") {
        out.push_str(&rest[..pos]);
        let mut after = &rest[pos + 6..];
        let mut count = 1usize;
        loop {
            let trimmed = after.trim_start_matches(|c| c == ' ' || c == '\t');
            if let Some(next) = trimmed.strip_prefix("&nbsp;") {
                count += 1;
                after = next;
            } else {
                break;
            }
        }
        if count >= 2 {
            out.push_str("  ");
        } else {
            out.push_str("&nbsp;");
        }
        rest = after;
    }
    out.push_str(rest);
    out.trim().to_string()
}

fn capture_region_to_png() -> Option<Vec<u8>> {
    let tmp = std::env::temp_dir().join("ovisocr3_ko_snip.png");
    let _ = std::fs::remove_file(&tmp);
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("screencapture")
            .args(["-i", "-x", tmp.to_str()?])
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
    }
    #[cfg(target_os = "linux")]
    {
        let status = Command::new("sh")
            .args([
                "-c",
                &format!(
                    "(command -v grim >/dev/null && command -v slurp >/dev/null && grim -g \"$(slurp)\" '{p}') || (command -v gnome-screenshot >/dev/null && gnome-screenshot -a -f '{p}') || (command -v spectacle >/dev/null && spectacle -r -b -n -o '{p}') || (command -v scrot >/dev/null && scrot -s '{p}')",
                    p = tmp.display()
                ),
            ])
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("explorer").arg("ms-screenclip:").status();
        return None;
    }
    if Path::new(&tmp).is_file() {
        std::fs::read(&tmp).ok()
    } else {
        None
    }
}

fn trigger_capture(app: &AppHandle) {
    let app_handle = app.clone();
    std::thread::spawn(move || {
        if let Some(png) = capture_region_to_png() {
            let b64 = base64::engine::general_purpose::STANDARD.encode(png);
            if let Some(win) = app_handle.get_webview_window("main") {
                let _ = win.show();
                let _ = win.set_focus();
            }
            let _ = app_handle.emit(
                "ocr-screenshot-captured",
                serde_json::json!({ "image_b64": b64 }),
            );
        }
    });
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state() == ShortcutState::Pressed {
                        trigger_capture(app);
                    }
                })
                .build(),
        )
        .manage(LlamaState {
            port: Mutex::new(None),
            child: Mutex::new(None),
            status: Mutex::new("idle".into()),
        })
        .setup(|app| {
            // Register global shortcut: Cmd+Shift+O (macOS) / Ctrl+Shift+O (Win/Linux)
            #[cfg(target_os = "macos")]
            let shortcut = Shortcut::new(Some(Modifiers::SUPER | Modifiers::SHIFT), Code::KeyO);
            #[cfg(not(target_os = "macos"))]
            let shortcut = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::SHIFT), Code::KeyO);
            let _ = app.global_shortcut().register(shortcut);

            // Native app menu bar (with About OvisKo + standard Edit/Quit shortcuts)
            let app_about = MenuItem::with_id(app, "about", "About OvisKo", true, None::<&str>)?;
            let app_submenu = Submenu::with_items(
                app,
                "OvisKo",
                true,
                &[
                    &app_about,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::hide(app, None)?,
                    &PredefinedMenuItem::hide_others(app, None)?,
                    &PredefinedMenuItem::show_all(app, None)?,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::quit(app, None)?,
                ],
            )?;
            let edit_submenu = Submenu::with_items(
                app,
                "Edit",
                true,
                &[
                    &PredefinedMenuItem::undo(app, None)?,
                    &PredefinedMenuItem::redo(app, None)?,
                    &PredefinedMenuItem::separator(app)?,
                    &PredefinedMenuItem::cut(app, None)?,
                    &PredefinedMenuItem::copy(app, None)?,
                    &PredefinedMenuItem::paste(app, None)?,
                    &PredefinedMenuItem::select_all(app, None)?,
                ],
            )?;
            let app_menu = Menu::with_items(app, &[&app_submenu, &edit_submenu])?;
            app.set_menu(app_menu)?;
            app.on_menu_event(|app, event| {
                if event.id.as_ref() == "about" {
                    if let Some(w) = app.get_webview_window("main") {
                        let _ = w.show();
                        let _ = w.set_focus();
                    }
                    let _ = app.emit("open-about", ());
                }
            });

            // Menu bar / System tray (single icon with explicit bitmap for all OSes)
            let open_i = MenuItem::with_id(app, "open", "Open OvisKo", true, None::<&str>)?;
            let snip_i = MenuItem::with_id(
                app,
                "snip",
                if cfg!(target_os = "macos") {
                    "Capture Region (Cmd+Shift+O)"
                } else {
                    "Capture Region (Ctrl+Shift+O)"
                },
                true,
                None::<&str>,
            )?;
            let about_i = MenuItem::with_id(app, "about", "About OvisKo", true, None::<&str>)?;
            let quit_i = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open_i, &snip_i, &about_i, &quit_i])?;
            let tray_icon = tauri::image::Image::from_bytes(include_bytes!("../icons/tray-icon.png"))?;
            let tray_builder = TrayIconBuilder::with_id("main");
            #[cfg(target_os = "macos")]
            let tray_builder = tray_builder.icon_templated(tray_icon);
            #[cfg(not(target_os = "macos"))]
            let tray_builder = tray_builder.icon(tray_icon);
            let _tray = tray_builder
                .tooltip("OvisKo (Cmd/Ctrl+Shift+O to capture)")
                .menu(&menu)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "snip" => trigger_capture(app),
                    "about" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                        let _ = app.emit("open-about", ());
                    }
                    "quit" => {
                        kill_llama_child(app);
                        app.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;

            // Start downloading/booting llama-server in the background
            let handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let _ = ensure_backend_ready(handle).await;
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                kill_llama_child(window.app_handle());
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_status,
            ocr_image,
            get_markitdown_status,
            setup_markitdown
        ])
        .build(tauri::generate_context!())
        .expect("error while building OvisKo desktop app")
        .run(|app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                kill_llama_child(app_handle);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::clean_ocr_markdown;

    #[test]
    fn cleans_blank_form_artifacts() {
        let raw = "1. 일반관리비 금 칠만 &...... 원정(₩70,000) & > 2. 전기료&nbsp;&nbsp;&nbsp;원정";
        let cleaned = clean_ocr_markdown(raw);
        assert!(!cleaned.contains("&......"));
        assert!(!cleaned.contains("& >"));
        assert!(!cleaned.contains("&nbsp;&nbsp;"));
        assert!(cleaned.contains("일반관리비"));
        assert!(cleaned.contains("원정(₩70,000)"));
        assert_eq!(clean_ocr_markdown("단일&nbsp;공백"), "단일&nbsp;공백");
    }
}
