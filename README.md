# OvisOCR3-Ko

**100% local, 0.86B single-pass Korean OCR model** fine-tuned from [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (`Qwen3.5-0.8B`, Apache 2.0) — packaged with the standalone **OvisKo** desktop app, CLI, and **Microsoft MarkItDown** plugin.

Scored **`0.892`** on all **877 public pages**[^1] of [`KoOCR-Bench v2`](https://huggingface.co/datasets/schift-io/koocr-bench-v2) in a single pass (+1.2 pts over `OvisOCR3` Base, **+6.0 pts** on real Korean handwriting `0.806 → 0.866`), outperforming `Upstage Document Parse` (`0.868`), 2-stage `PaddleOCR-VL-1.8` (`0.864`), `chandra-ocr-2` (`0.860`), `NAVER CLOVA OCR` (`0.853`), and `Qwen3.8-27B` (`0.852`).

![OvisOCR3-Ko Open-Weight Efficiency Frontier and KoOCR-Bench v2 Ranking (API vs. Open Models)](./assets/benchmark_overview.png)

## Desktop App

**OvisKo** is a lightweight (~15 MB native Tauri app for macOS, Windows, and Linux) that is simple to set up—just drop a PDF or image for 100% offline Korean OCR with a `KO`/`EN` interface and one-click Excel table copy. It also works out of the box as a local **Microsoft MarkItDown** backend via its OpenAI-compatible endpoint.

![OvisKo Desktop App — 100% Local Korean OCR on a Handwritten Housing Lease Contract](./assets/ovisko_demo_lease.png)
*OvisKo running 100% offline on Apple Silicon on Korea's official Housing Lease Standard Contract ([try the sample](./samples/demo_housing_lease_kr.png)).*

## Quick Start

### AI Agent Setup (Copy & Paste — Desktop App + Backend)

Copy the prompt below (click the copy icon in the top-right corner) and paste it into **Claude Code, Codex, Cursor, Windsurf, or Antigravity**:

```text
Follow https://raw.githubusercontent.com/avinist/OvisOCR-Ko/main/AGENT_SETUP.md to install llama.cpp, download avinist/OvisOCR3-Ko-GGUF (Q8_0 + mmproj-F16), build and launch the OvisKo desktop app for my OS, verify http://127.0.0.1:7861/health, and optionally configure it as my local Microsoft MarkItDown backend.
```

## Model Details

| Attribute | Value |
|---|---|
| **Base Model** | [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (`Qwen3_5ForConditionalGeneration`) |
| **Size** | 0.86B (`~2.1 GB` BF16 · `~1.3 GB` Q8_0 GGUF + mmproj) |
| **Languages** | Korean (`ko`), English (`en`), plus multilingual inherited from `OvisOCR3` |
| **Output** | Markdown + inline HTML `<table>` + LaTeX math |
| **Weights** | [`avinist/OvisOCR3-Ko`](https://huggingface.co/avinist/OvisOCR3-Ko) (BF16) · [`avinist/OvisOCR3-Ko-GGUF`](https://huggingface.co/avinist/OvisOCR3-Ko-GGUF) (`Q8_0`, `F16`, `mmproj`) |
| **Showcase** | [`avinist/OvisOCR3-Ko-Showcase`](https://huggingface.co/spaces/avinist/OvisOCR3-Ko-Showcase) |
| **License** | Apache 2.0 |

## Key Highlights

- **#1 Open-Weight Score (`0.892`):** Single forward pass with no external layout detector, ahead of 2-stage and up to 27B open baselines.
- **Handwriting Leap (`0.866`):** **+6.0 pts** over `OvisOCR3` Base (`10.30%` CER on `RW11`, `16.52%` on `Owner20`, `1.000` reading order, `0` foreign leakage).
- **Clean Korean Output:** `0.917` printed text, `0.968` reading order, and **`0.18` foreign-script chars/page** (**96.0%** zero-leakage printed pages, 47× lower than `OvisOCR2` Base).
- **Drop-In Compatible:** Runs locally via `OvisKo`, `ovisko` CLI, `MarkItDown`, `llama.cpp`, `vLLM`, or `transformers`.

## Benchmark Results (`KoOCR-Bench v2`)

| Model | Params | Mode | Eval Set | Total | Tables (50%) | Text (20%) | Handwriting (20%) | Order (10%) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **OvisOCR3-Ko (Ours)** | **0.86B** | **1-pass** | **877p public** | **0.892** | **0.878** | **0.917** | **0.866** | **0.968** |
| OvisOCR3 Base | 0.86B | 1-pass | 877p public | 0.880 | 0.877 | 0.917 | 0.806 | 0.969 |
| Upstage Document Parse | API | API | 1,070p | 0.868 | 0.856 | 0.838 | 0.901 | 0.918 |
| PaddleOCR-VL-1.8 | 0.9B+ | 2-stage | 1,070p | 0.864 | 0.881 | 0.817 | 0.811 | 0.978 |
| chandra-ocr-2 | ~4B | 1-pass | 1,070p | 0.860 | 0.886 | 0.804 | 0.816 | 0.933 |
| NAVER CLOVA OCR | API | API | 1,070p | 0.853 | 0.874 | 0.736 | 0.943 | 0.800 |
| Qwen3.8-27B-FP8 | 27B | 1-pass | 1,070p | 0.852 | 0.883 | 0.862 | 0.724 | 0.931 |
| PaddleOCR-VL-1.6 | 0.9B+ | 2-stage | 1,070p | 0.851 | 0.879 | 0.814 | 0.755 | 0.976 |
| OvisOCR2-Ko | 0.86B | 1-pass | 877p public | 0.849 | 0.882 | 0.830 | 0.748 | 0.925 |
| OCRia-1 | 4B | 1-pass | 1,070p | 0.841 | 0.889 | 0.801 | 0.718 | 0.929 |
| OvisOCR2 Base | 0.86B | 1-pass | 877p public | 0.792 | 0.845 | 0.787 | 0.594 | 0.933 |
| LightOnOCR-3-0.8B | 0.8B | 1-pass | 1,070p | 0.776 | 0.848 | 0.861 | 0.435 | 0.928 |

> *Baselines marked `1,070p` come from [`schift-io/KoOCRBench_Latest`](https://huggingface.co/spaces/schift-io/KoOCRBench_Latest) (includes a 193-page private holdout); `OvisOCR*` models are evaluated on all 877 public pages (`missing=0`) with the official `koocr_total_v3.py` script.*

<details>
<summary><strong>Per-Slice Breakdown (877 Public Pages)</strong></summary>

![OvisOCR3-Ko Per-Slice Accuracy and Foreign-Script Leakage](./assets/per_slice_and_leaks.png)

| Slice | Pages | Metric | OvisOCR3 Base | OvisOCR3-Ko |
|---|---:|---|---:|---:|
| `medical_form_synth` | 47 | 1 − CER | 0.9902 | **0.9976** |
| `accounting_table` | 87 | TEDS | **0.9965** | 0.9933 |
| `patent_exp` | 85 | 1 − CER | 0.9798 | **0.9810** |
| `kdi_headings` | 78 | 1 − CER | 0.9749 | **0.9782** |
| `gwanbo_table` | 81 | 1 − CER | **0.9697** | 0.9496 |
| `drug_label` | 80 | 1 − CER | 0.9100 | **0.9176** |
| `handwritten_rw11` | 90 | 1 − CER | 0.8246 | **0.8970** |
| `kostat_wide` | 80 | TEDS | 0.8754 | **0.8782** |
| `handwritten_owner20` | 18 | 1 − CER | 0.7882 | **0.8348** |
| `suneung2026` | 87 | 1 − CER | **0.8267** | 0.8181 |
| `user_real` | 58 | 1 − CER | 0.7676 | **0.7743** |
| `tables` | 86 | TEDS | 0.7579 | **0.7621** |

</details>

## Training Summary

Fine-tuned from `ATH-MaaS/OvisOCR3` on **~6.3K Korean document pages** (public government/statistical complex-table PDFs, AI-Hub scanned handwriting, and targeted exam/photo pages) and merged via **WiSE-FT** (`0.45 × base + 0.55 × fine-tuned`) to boost handwriting and script fidelity without losing table generalization.

## Manual Installation & Usage

### OvisKo Desktop App (macOS, Windows, Linux)

1. Install [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` on macOS, `winget install ggml.llamacpp` on Windows, or a prebuilt `b*` tarball on Linux).
2. Download the installer (`.dmg`, `.msi`/`.exe`, `.AppImage`/`.deb`) from **[GitHub Releases](https://github.com/avinist/OvisOCR-Ko/releases/latest)** and open **OvisKo** — it auto-downloads `Q8_0` (`1.1 GB`) + `mmproj-F16` (`196 MB`) on first launch (`Cmd/Ctrl+Shift+O` screen snip, `KO`/`EN` UI, 1-click **MarkItDown** setup).

### CLI, Local Web UI & MarkItDown Plugin (`uvx`)

```bash
# Local drag-and-drop Web UI
uvx --from git+https://github.com/avinist/OvisOCR-Ko ovisko serve

# CLI OCR (PDF or image)
uvx --from git+https://github.com/avinist/OvisOCR-Ko ovisko ocr scan.pdf -o scan.md
uvx --from git+https://github.com/avinist/OvisOCR-Ko ovisko ocr page.png --json

# Register as a local Microsoft MarkItDown backend
uvx --from git+https://github.com/avinist/OvisOCR-Ko ovisko setup-markitdown
```

### `llama.cpp` / LM Studio (macOS, Windows, Linux)

```bash
llama-server \
  -hf avinist/OvisOCR3-Ko-GGUF:Q8_0 \
  --host 127.0.0.1 --port 8080 \
  -c 16384 -ngl 99 --flash-attn on --jinja \
  --image-max-tokens 4096
```

### With `vLLM` (Linux / CUDA)

```bash
vllm serve avinist/OvisOCR3-Ko --dtype bfloat16 --max-model-len 16384
```

<details>
<summary>Python client example (OpenAI SDK)</summary>

```python
import base64
from openai import OpenAI

PROMPT = (
    "\nExtract all readable content from the image in natural human reading order and output the "
    "result as a single Markdown document. For charts or images, represent them using an HTML "
    'image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, '
    "where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). "
    "Format formulas as LaTeX. Format "
    "tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve "
    "the original text without translation or paraphrasing."
)

b64 = base64.b64encode(open("page.png", "rb").read()).decode("ascii")
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="avinist/OvisOCR3-Ko",
    temperature=0.0,
    max_tokens=8192,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": PROMPT},
    ]}],
)
print(resp.choices[0].message.content)
```

</details>

### With `transformers`

<details>
<summary>Python inference example</summary>

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "avinist/OvisOCR3-Ko"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

image = Image.open("page.png").convert("RGB")
messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
print(processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

</details>

## Limitations

- Dense multi-table spreads, heavily merged borderless tables, or degraded handheld photos can still trail frontier cloud APIs.
- Very cursive or low-contrast handwriting may introduce character substitutions; rare Hanja may occasionally normalize to Hangul.

## Citation & License

Built on [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (Apache 2.0), evaluated on [`schift-io/koocr-bench-v2`](https://huggingface.co/datasets/schift-io/koocr-bench-v2), with Korean handwriting training data derived from AI-Hub. Released under **Apache 2.0**.

```bibtex
@misc{ovisocr3ko2027,
  title  = {OvisOCR3-Ko: Single-Pass 0.86B Korean OCR and Document Parsing},
  author = {avinist},
  year   = {2027},
  url    = {https://huggingface.co/avinist/OvisOCR3-Ko}
}
```

[^1]: Benchmark on the 193-page private hold-out dataset is pending.
