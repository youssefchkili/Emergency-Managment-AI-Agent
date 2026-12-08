"""Convert docs/report.md into docs/report.pdf.

Steps: Markdown -> HTML (with a clean, Apple-like stylesheet and the Mermaid
diagram rendered in the page) -> PDF printed by a headless Edge or Chrome.

Run with:  python docs/build_pdf.py
Needs:     pip install -r docs/requirements-docs.txt, and Edge or Chrome installed.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS / "report.md"
HTML_FILE = DOCS / "report.html"
PDF_FILE = DOCS / "report.pdf"
RENDER_WAIT_MS = 10000  # time given to the page to load and draw the diagram

BROWSERS = (  # Chrome first: headless Edge sometimes exits without printing
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "google-chrome", "chromium", "chrome",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "msedge",
)

STYLE = """
@page { size: A4; margin: 22mm 20mm 20mm 20mm;
        @bottom-center { content: counter(page); font: 9pt 'Segoe UI', sans-serif; color: #86868b; } }
@page :first { @bottom-center { content: none; } }
* { box-sizing: border-box; }
body { font-family: -apple-system, 'SF Pro Text', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
       color: #1d1d1f; font-size: 10.5pt; line-height: 1.55; margin: 0; }
h1, h2, h3 { font-weight: 600; letter-spacing: -0.01em; line-height: 1.2; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; }
.cover h1 { font-size: 34pt; margin: 0 0 6mm 0; letter-spacing: -0.02em; }
.cover p { font-size: 13pt; color: #6e6e73; margin: 2mm 0; }
.cover blockquote { margin-top: 18mm; font-size: 10pt; }
h2 { font-size: 21pt; margin: 0 0 6mm 0; break-before: page; }
h3 { font-size: 13.5pt; margin: 8mm 0 3mm 0; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
a { color: #0071e3; text-decoration: none; }
hr { display: none; }
blockquote { margin: 4mm 0; padding: 3mm 5mm; background: #f5f5f7; border-radius: 10px;
             color: #424245; }
blockquote p { margin: 0; }
code { font-family: 'SF Mono', Consolas, 'Courier New', monospace; font-size: 9pt;
       background: #f5f5f7; padding: 0.5mm 1.2mm; border-radius: 4px; }
pre { background: #f5f5f7; border-radius: 10px; padding: 4mm 5mm; overflow-wrap: anywhere;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.3pt; line-height: 1.45; }
table { border-collapse: collapse; width: 100%; margin: 4mm 0; font-size: 9pt; break-inside: avoid; }
th { text-align: left; font-weight: 600; color: #6e6e73; border-bottom: 1px solid #d2d2d7;
     padding: 2mm 2.5mm; }
td { border-bottom: 1px solid #e8e8ed; padding: 2mm 2.5mm; vertical-align: top; }
.mermaid { display: flex; justify-content: center; margin: 6mm 0; break-inside: avoid; }
.mermaid svg { width: 100% !important; max-width: 100% !important; max-height: 150mm; height: auto; }
img { display: block; width: 100%; border: 1px solid #e8e8ed; border-radius: 10px; margin: 4mm 0; break-inside: avoid; }
.toc ul { list-style: none; padding-left: 0; }
.toc li { padding: 1.5mm 0; border-bottom: 1px solid #f0f0f2; font-size: 11pt; }
"""

MERMAID = """
<script type="module">
  import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
  mermaid.initialize({ startOnLoad: true, theme: 'neutral',
                       themeVariables: { fontFamily: 'Segoe UI, sans-serif', fontSize: '13px' } });
</script>
"""


def github_slug(value: str, separator: str = "-") -> str:
    """Anchor ids like GitHub's, so the table of contents links keep working."""
    value = re.sub(r"[^\w\- ]", "", value.strip().lower())
    return value.replace(" ", separator)


def mermaid_blocks_to_html(text: str) -> str:
    """Replace ```mermaid fences with <div class="mermaid"> blocks drawn in the page."""
    return re.sub(r"```mermaid\n(.*?)```", lambda m: f'<div class="mermaid">\n{m.group(1)}</div>',
                  text, flags=re.S)


def split_cover(html: str) -> str:
    """Wrap everything before the first <hr> (title, team, disclaimer) in a cover page."""
    head, _, rest = html.partition("<hr />")
    return f'<section class="cover">{head}</section>{rest}'


def mark_toc(html: str) -> str:
    """Give the table-of-contents list its own style."""
    return html.replace('<h2 id="table-of-contents">Table of contents</h2>\n<ol>',
                        '<h2 id="table-of-contents">Table of contents</h2>\n<ol class="toc-list">', 1)


def build_html() -> str:
    """Render the Markdown report as a full HTML page."""
    text = mermaid_blocks_to_html(SOURCE.read_text(encoding="utf-8"))
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"],
                             extension_configs={"toc": {"slugify": github_slug}})
    body = mark_toc(split_cover(body))
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>Integrated Intelligent Agent for Emergency Management</title>"
            f"<style>{STYLE}</style>{MERMAID}</head><body>{body}</body></html>")


def find_browser() -> str:
    """Path of an installed Edge or Chrome."""
    for candidate in BROWSERS:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise SystemExit("Edge or Chrome is required to print the PDF.")


def print_pdf(browser: str) -> None:
    """Ask the headless browser to print the HTML page into a PDF.

    A separate temporary profile keeps the job from being handed to an open browser window.
    """
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--virtual-time-budget={RENDER_WAIT_MS}",
                        f"--print-to-pdf={PDF_FILE}", HTML_FILE.as_uri()],
                       check=True, capture_output=True, timeout=120)


def main() -> None:
    HTML_FILE.write_text(build_html(), encoding="utf-8")
    PDF_FILE.unlink(missing_ok=True)  # never report an old PDF as the new one
    print_pdf(find_browser())
    if not PDF_FILE.exists():
        sys.exit("The PDF was not created.")
    print(f"PDF written to {PDF_FILE}")


if __name__ == "__main__":
    main()
