"""Shared ReportLab + Matplotlib Mathtext PDF generation utilities for academic and technical documents."""

from __future__ import annotations

import hashlib
import html as _html
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent.parent
FORMULA_CACHE = ROOT / "results" / "graphs" / "formulas"


def escape_xml(text: str) -> str:
    """Escape XML special characters for safe ReportLab Paragraph rendering."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def get_styles() -> dict:
    """Create a cohesive, clean typographic style palette."""
    base = getSampleStyleSheet()
    styles = {
        "TitleCover": ParagraphStyle(
            "TitleCover",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            textColor=colors.HexColor("#0F172A"),
            alignment=TA_LEFT,
            spaceAfter=10,
        ),
        "SubtitleCover": ParagraphStyle(
            "SubtitleCover",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#334155"),
            spaceAfter=16,
        ),
        "PaperTitle": ParagraphStyle(
            "PaperTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=16.5,
            leading=21,
            textColor=colors.HexColor("#0F172A"),
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "PaperMeta": ParagraphStyle(
            "PaperMeta",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#475569"),
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17.5,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.2,
            leading=15,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "H3": ParagraphStyle(
            "H3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            leading=13.5,
            textColor=colors.HexColor("#1E40AF"),
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.6,
            leading=13.8,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "BodyLeft": ParagraphStyle(
            "BodyLeft",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.6,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_LEFT,
            spaceAfter=5,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.4,
            leftIndent=14,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=3.5,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#475569"),
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=9,
        ),
        "Code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.6,
            leading=9.8,
            textColor=colors.HexColor("#0F172A"),
            leftIndent=4,
            rightIndent=4,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.8,
            textColor=colors.HexColor("#0F172A"),
            alignment=TA_LEFT,
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.1,
            leading=12.8,
            textColor=colors.HexColor("#1E3A8A"),
        ),
    }
    return styles


def make_bullet(text_html: str, styles: dict) -> Paragraph:
    return Paragraph(f"&bull;&nbsp;{text_html}", styles["Bullet"])


def make_callout(title: str, body_html: str, styles: dict, bg="#EFF6FF", border="#2563EB") -> Table:
    content = Paragraph(f"<b>{escape_xml(title)}:</b> {body_html}", styles["Callout"])
    tbl = Table([[content]], colWidths=[16.8 * cm])
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor(border)),
            ("LINEBEFORE", (0, 0), (0, -1), 3.2, colors.HexColor(border)),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    return tbl


def make_code_block(code_str: str, styles: dict, max_line_len: int = 96, chunk_lines: int = 24) -> Table:
    """Render a wrapped, lightly shaded monospace code block that safely splits across pages."""
    wrapped_lines: List[str] = []
    for raw_line in code_str.rstrip().splitlines():
        if len(raw_line) <= max_line_len:
            wrapped_lines.append(raw_line)
        else:
            line = raw_line
            while len(line) > max_line_len:
                wrapped_lines.append(line[:max_line_len])
                line = "    " + line[max_line_len:]
            wrapped_lines.append(line)
    if not wrapped_lines:
        wrapped_lines = [""]
    rows = [
        [Preformatted("\n".join(wrapped_lines[i : i + chunk_lines]), styles["Code"])]
        for i in range(0, len(wrapped_lines), chunk_lines)
    ]
    tbl = Table(rows, colWidths=[16.8 * cm], splitByRow=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, colors.HexColor("#334155")),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ("TOPPADDING", (0, 0), (0, 0), 6),
        ("BOTTOMPADDING", (0, -1), (0, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    styles: dict,
    col_widths_cm: Optional[Sequence[float]] = None,
) -> Table:
    """Create a styled ReportLab table with wrapped Paragraph cells."""
    total_w = 16.8 * cm
    if col_widths_cm is None:
        w_each = total_w / max(len(headers), 1)
        col_widths = [w_each] * len(headers)
    else:
        col_widths = [w * cm for w in col_widths_cm]

    data = [[Paragraph(escape_xml(str(h)), styles["TableHeader"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(escape_xml(str(cell)), styles["TableCell"]) for cell in row])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
        ])
    )
    return tbl


def make_figure(
    img_path: Path,
    caption: str,
    styles: dict,
    max_width_cm: float = 16.4,
    max_height_cm: float = 10.5,
) -> KeepTogether:
    """Embed an image preserving aspect ratio alongside its caption."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / max(ih, 1)
    w_pt = max_width_cm * cm
    h_pt = w_pt / aspect
    max_h_pt = max_height_cm * cm
    if h_pt > max_h_pt:
        h_pt = max_h_pt
        w_pt = h_pt * aspect
    img = Image(str(img_path), width=w_pt, height=h_pt)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(caption, styles["Caption"])])


def render_formula_figure(
    mathtext_expr: str,
    caption: str,
    styles: dict,
    width_cm: float = 13.0,
) -> KeepTogether:
    """Render a crisp display equation via matplotlib mathtext and embed it centered."""
    FORMULA_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(mathtext_expr.encode("utf-8")).hexdigest()[:12]
    out_png = FORMULA_CACHE / f"eq_{key}.png"
    if not out_png.exists():
        fig = plt.figure(figsize=(8.0, 0.85))
        fig.patch.set_facecolor("#F8FAFC")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.5, 0.5, mathtext_expr, ha="center", va="center", fontsize=13.5, color="#0F172A")
        fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.12, facecolor="#F8FAFC")
        plt.close(fig)
    return make_figure(out_png, caption, styles, max_width_cm=width_cm, max_height_cm=2.2)


def build_pdf_doc(output_path: Path, story: list, header_title: str) -> Path:
    """Compile a ReportLab story into a numbered A4 PDF with headers and footers."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _draw_chrome(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(2.0 * cm, A4[1] - 1.35 * cm, header_title[:85])
        canvas.drawRightString(A4[0] - 2.0 * cm, 1.25 * cm, f"Page {doc.page}")
        canvas.drawString(2.0 * cm, 1.25 * cm, "AI-VISION-SYSTEM Technical Documentation")
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(2.0 * cm, A4[1] - 1.50 * cm, A4[0] - 2.0 * cm, A4[1] - 1.50 * cm)
        canvas.line(2.0 * cm, 1.65 * cm, A4[0] - 2.0 * cm, 1.65 * cm)
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.1 * cm,
        bottomMargin=2.1 * cm,
        title=header_title,
    )
    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    return output_path


def _format_inline_md(text: str) -> str:
    """Convert inline Markdown (**bold**, *italic*, `code`, [label](url)) into safe HTML."""
    code_tokens: List[str] = []

    def _stash_code(m: re.Match) -> str:
        code_tokens.append(f"<code>{_html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    raw = re.sub(r"`([^`]+)`", _stash_code, str(text))
    escaped = _html.escape(raw)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        r'<a href="\2" target="_blank" rel="noreferrer">\1</a>',
        escaped,
    )
    for idx, snippet in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", snippet)
    return escaped


def markdown_to_html(md_text: str, title: str, subtitle: str = "") -> str:
    """Render clean Markdown into a human-readable, printable standalone HTML document."""
    lines = md_text.splitlines()
    body_parts: List[str] = []
    i = 0

    def _is_table_sep(line: str) -> bool:
        s = line.strip()
        return "|" in s and bool(re.match(r"^\|?[\s:\-|]+\|?$", s))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: List[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            cls_attr = f' class="lang-{_html.escape(lang)}"' if lang else ""
            body_parts.append(f"<pre><code{cls_attr}>{_html.escape(chr(10).join(code_lines))}</code></pre>")
            continue

        # Image on its own line: ![caption](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            cap, src = img_m.group(1), img_m.group(2)
            body_parts.append(
                f'<figure><img src="{_html.escape(src)}" alt="{_html.escape(cap)}" loading="lazy" />'
                f'<figcaption>{_html.escape(cap)}</figcaption></figure>'
            )
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^---+$", stripped):
            body_parts.append("<hr />")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            htext = hm.group(2).strip()
            slug = re.sub(r"[^a-z0-9]+", "-", htext.lower()).strip("-")
            body_parts.append(f'<h{lvl} id="{slug}">{_format_inline_md(htext)}</h{lvl}>')
            i += 1
            continue

        # GFM Table
        if "|" in stripped and i + 1 < len(lines) and _is_table_sep(lines[i + 1]):
            def _split_row(r: str) -> List[str]:
                parts = [c.strip() for c in r.strip().strip("|").split("|")]
                return parts

            headers = _split_row(stripped)
            i += 2  # skip header + separator
            t_html = ['<div class="table-wrap"><table><thead><tr>']
            for h in headers:
                t_html.append(f"<th>{_format_inline_md(h)}</th>")
            t_html.append("</tr></thead><tbody>")
            while i < len(lines) and "|" in lines[i].strip() and lines[i].strip():
                cells = _split_row(lines[i])
                t_html.append("<tr>")
                for c in cells:
                    t_html.append(f"<td>{_format_inline_md(c)}</td>")
                t_html.append("</tr>")
                i += 1
            t_html.append("</tbody></table></div>")
            body_parts.append("".join(t_html))
            continue

        # Blockquote / Callout
        if stripped.startswith(">"):
            q_lines: List[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            body_parts.append(f'<blockquote class="callout">{_format_inline_md(" ".join(q_lines))}</blockquote>')
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items: List[str] = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                items.append(f"<li>{_format_inline_md(item_txt)}</li>")
                i += 1
            body_parts.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{_format_inline_md(item_txt)}</li>")
                i += 1
            body_parts.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Plain paragraph (coalesce consecutive plain lines)
        p_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith(">")
                or nxt.startswith("---")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^!\[", nxt)
                or ("|" in nxt and i + 1 < len(lines) and _is_table_sep(lines[i + 1]))
            ):
                break
            p_lines.append(nxt)
            i += 1
        body_parts.append(f"<p>{_format_inline_md(' '.join(p_lines))}</p>")

    sub_html = f'<p class="doc-sub">{_html.escape(subtitle)}</p>' if subtitle else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_html.escape(title)}</title>
  <style>
    :root {{ --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #475569; --border: #e2e8f0; --accent: #1d4ed8; --code-bg: #f1f5f9; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; background: var(--bg); color: var(--text); line-height: 1.65; }}
    .topbar {{ position: sticky; top: 0; z-index: 20; background: #0f172a; color: #f8fafc; padding: 10px 24px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #1e293b; }}
    .topbar .brand {{ font-weight: 700; font-size: 14px; letter-spacing: 0.02em; }}
    .topbar button {{ background: #2563eb; color: #fff; border: none; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600; }}
    .topbar button:hover {{ background: #1d4ed8; }}
    .container {{ max-width: 960px; margin: 28px auto; background: var(--card); padding: 40px 48px; border-radius: 12px; border: 1px solid var(--border); box-shadow: 0 4px 20px rgba(15, 23, 42, 0.06); }}
    .doc-sub {{ color: var(--muted); font-size: 15px; margin-top: -6px; margin-bottom: 24px; }}
    h1 {{ font-size: 28px; line-height: 1.25; color: #0f172a; margin-top: 0; border-bottom: 2px solid var(--border); padding-bottom: 12px; }}
    h2 {{ font-size: 20px; color: #1e3a8a; margin-top: 30px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
    h3 {{ font-size: 16px; color: #0f172a; margin-top: 22px; }}
    h4 {{ font-size: 14px; color: #1e40af; margin-top: 16px; }}
    p {{ margin: 10px 0; }}
    ul, ol {{ padding-left: 22px; margin: 10px 0; }}
    li {{ margin: 5px 0; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.88em; background: var(--code-bg); padding: 2px 5px; border-radius: 4px; color: #0f172a; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 14px 16px; border-radius: 8px; overflow-x: auto; font-size: 13px; line-height: 1.5; margin: 14px 0; }}
    pre code {{ background: transparent; color: inherit; padding: 0; font-size: inherit; }}
    blockquote.callout {{ margin: 16px 0; padding: 12px 16px; background: #eff6ff; border-left: 4px solid var(--accent); border-radius: 0 8px 8px 0; color: #1e3a8a; }}
    .table-wrap {{ overflow-x: auto; margin: 16px 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th {{ background: #1e3a8a; color: #ffffff; text-align: left; padding: 9px 12px; font-weight: 600; }}
    td {{ border: 1px solid var(--border); padding: 8px 12px; vertical-align: top; }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    figure {{ margin: 22px 0; text-align: center; background: #f8fafc; padding: 14px; border-radius: 8px; border: 1px solid var(--border); }}
    figure img {{ max-width: 100%; height: auto; border-radius: 6px; }}
    figcaption {{ margin-top: 8px; font-size: 12.5px; color: var(--muted); font-style: italic; }}
    hr {{ border: none; border-top: 1px solid var(--border); margin: 26px 0; }}
    @media print {{ .topbar {{ display: none; }} .container {{ box-shadow: none; border: none; margin: 0; padding: 0; }} }}
  </style>
</head>
<body>
  <div class="topbar">
    <span class="brand">AI VisionGuard &bull; Human-Readable Technical Documentation</span>
    <button onclick="window.print()">Print / Save PDF</button>
  </div>
  <main class="container">
    {sub_html}
    {''.join(body_parts)}
  </main>
</body>
</html>
"""


def write_human_doc_formats(docs_dir: Path, stem: str, md_text: str, title: str, subtitle: str = "") -> tuple[Path, Path]:
    """Write paired human-readable Markdown (.md) and clean web HTML (.html) files."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / f"{stem}.md"
    html_path = docs_dir / f"{stem}.html"
    md_path.write_text(md_text.rstrip() + "\n", encoding="utf-8")
    html_path.write_text(markdown_to_html(md_text, title=title, subtitle=subtitle), encoding="utf-8")
    return md_path, html_path
