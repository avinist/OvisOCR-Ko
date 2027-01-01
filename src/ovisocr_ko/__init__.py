"""OvisOCR3-Ko: Local single-pass Korean OCR CLI & web UI."""

__version__ = "0.3.0"

GGUF_REPO = "avinist/OvisOCR3-Ko-GGUF"

MODEL_FILES = {
    "Q8_0": "OvisOCR3-Ko-Q8_0.gguf",
    "F16": "OvisOCR3-Ko-F16.gguf",
}

MMPROJ_FILES = {
    "F16": "mmproj-OvisOCR3-Ko-F16.gguf",
    "BF16": "mmproj-OvisOCR3-Ko-BF16.gguf",
}

DEFAULT_PROMPT = (
    "\nExtract all readable content from the image in natural human reading order and output the "
    "result as a single Markdown document. For charts or images, represent them using an HTML "
    'image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, '
    "where left, top, right, bottom are bounding box coordinates scaled to [0, 1000). "
    "Format formulas as LaTeX. Format "
    "tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. Preserve "
    "the original text without translation or paraphrasing."
)

# Semantic exit codes
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NOT_FOUND = 3
EXIT_TRANSIENT = 75
EXIT_CONFIG = 78
