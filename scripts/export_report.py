"""Generazione riproducibile del report tecnico in PDF (ReportLab) e DOCX (python-docx).

Converte ``docs/technical_report.md`` in ``docs/technical_report.pdf`` e
``docs/technical_report.docx`` gestendo correttamente:
- formattazione inline nidificata (grassetto, corsivo, codice, link e formule);
- titoli con ``keepWithNext`` (nessun titolo orfano a fondo pagina);
- tabelle Markdown con header ripetuto e wrap automatico;
- figure PNG incapsulate con didascalia legata all'immagine;
- metadati documento puliti e verifica automatica anti-artefatti (zero backtick/asterischi grezzi).
"""

from __future__ import annotations

import argparse
import re
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import Image as RLImage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = PROJECT_ROOT / "docs" / "technical_report.md"
DEFAULT_PDF = PROJECT_ROOT / "docs" / "technical_report.pdf"
DEFAULT_DOCX = PROJECT_ROOT / "docs" / "technical_report.docx"

# Regex inline ordinata per precedenza: codice -> grassetto+corsivo -> grassetto (che può contenere
# codice e corsivo annidati) -> corsivo -> link -> math inline.
_INLINE_TOKEN_RE = re.compile(
    r"(?P<code>`[^`]+`)"
    r"|(?P<bolditalic>\*\*\*(?:`[^`]+`|[^*\n])+?\*\*\*)"
    r"|(?P<bold>\*\*(?:`[^`]+`|\*[^*\n]+?\*|(?!\*\*).)+?\*\*)"
    r"|(?P<italic>(?<!\*)\*(?!\*)(?:`[^`]+`|[^*\n])+?(?<!\*)\*(?!\*))"
    r"|(?P<link>\[[^\]]+\]\([^)]+\))"
    r"|(?P<math>\$[^$\n]+?\$)"
)


@dataclass(frozen=True)
class InlineSpan:
    """Singolo frammento di testo inline con attributi stilistici."""

    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False


def latex_to_unicode(expr: str) -> str:
    """Converte espressioni LaTeX semplici in testo Unicode leggibile per PDF/DOCX."""
    s = expr.strip()
    # Risolve prima \text/\mathrm e comandi semplici così \frac matcha senza graffe annidate
    s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", s)
    s = s.replace(r"\%", "%").replace(r"\min", "min").replace(r"\max", "max")
    s = re.sub(r"\^\{\(([^(){}]+)\)\}", r"(\1)", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"(\1)", s)
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√\1", s)
    replacements = [
        (r"\Big(", "("),
        (r"\Big)", ")"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\in", "∈"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\to", "→"),
        (r"\pm", "±"),
        (r"\beta", "β"),
        (r"\Delta", "Δ"),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_inline(text: str) -> list[InlineSpan]:
    """Suddivide una riga Markdown in span stilistici senza lasciare asterischi/backtick."""
    spans: list[InlineSpan] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            spans.append(InlineSpan(text[pos : match.start()]))
        kind = match.lastgroup
        raw = match.group(0)
        if kind == "code":
            spans.append(InlineSpan(raw[1:-1], code=True))
        elif kind == "bolditalic":
            spans.append(InlineSpan(raw[3:-3], bold=True, italic=True))
        elif kind == "bold":
            inner = raw[2:-2]
            # Supporta eventuale codice inline o corsivo dentro il grassetto
            for sub in tokenize_inline(inner):
                spans.append(InlineSpan(sub.text, bold=True, italic=sub.italic, code=sub.code))
        elif kind == "italic":
            inner = raw[1:-1]
            for sub in tokenize_inline(inner):
                spans.append(InlineSpan(sub.text, bold=sub.bold, italic=True, code=sub.code))
        elif kind == "link":
            m_link = re.match(r"\[([^\]]+)\]\(([^)]+)\)", raw)
            if m_link:
                label = m_link.group(1)
                for sub in tokenize_inline(label):
                    spans.append(sub)
            else:
                spans.append(InlineSpan(raw))
        elif kind == "math":
            spans.append(InlineSpan(latex_to_unicode(raw[1:-1]), italic=True))
        pos = match.end()

    if pos < len(text):
        spans.append(InlineSpan(text[pos:]))
    return spans


def spans_to_rl_markup(
    spans: list[InlineSpan],
    *,
    code_size: float | None = None,
    code_color: str = "#1E293B",
) -> str:
    """Converte span inline in markup XML sicuro per ReportLab Paragraph."""
    parts: list[str] = []
    for sp in spans:
        esc = xml_escape(sp.text).replace("\n", "<br/>")
        if sp.code:
            size_attr = f' size="{code_size:.1f}"' if code_size is not None else ""
            chunk = f'<font name="Courier"{size_attr} color="{code_color}">{esc}</font>'
            if sp.bold:
                chunk = f"<b>{chunk}</b>"
            if sp.italic:
                chunk = f"<i>{chunk}</i>"
            parts.append(chunk)
        else:
            chunk = esc
            if sp.bold and sp.italic:
                chunk = f"<b><i>{chunk}</i></b>"
            elif sp.bold:
                chunk = f"<b>{chunk}</b>"
            elif sp.italic:
                chunk = f"<i>{chunk}</i>"
            parts.append(chunk)
    return "".join(parts)


def parse_markdown_blocks(md_text: str) -> list[dict[str, Any]]:
    """Parsing strutturato a blocchi del sorgente Markdown del report."""
    lines = md_text.splitlines()
    blocks: list[dict[str, Any]] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Linea orizzontale
        if stripped == "---":
            blocks.append({"type": "hr"})
            i += 1
            continue

        # Formula display $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            blocks.append({"type": "math", "text": latex_to_unicode(stripped[2:-2])})
            i += 1
            continue

        # Immagine ![caption](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            blocks.append({"type": "image", "caption": m_img.group(1), "path": m_img.group(2)})
            i += 1
            continue

        # Heading #, ##, ###
        m_head = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m_head:
            blocks.append(
                {"type": "heading", "level": len(m_head.group(1)), "text": m_head.group(2).strip()}
            )
            i += 1
            continue

        # Tabella Markdown
        if (
            stripped.startswith("|")
            and i + 1 < n
            and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip())
        ):

            def _split_md_row(row_line: str) -> list[str]:
                inner = row_line.strip().strip("|")
                cells: list[str] = []
                buf: list[str] = []
                in_code = False
                for ch in inner:
                    if ch == "`":
                        in_code = not in_code
                        buf.append(ch)
                    elif ch == "|" and not in_code:
                        cells.append("".join(buf).strip())
                        buf = []
                    else:
                        buf.append(ch)
                cells.append("".join(buf).strip())
                return cells

            header = _split_md_row(stripped)
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_md_row(lines[i]))
                i += 1
            blocks.append({"type": "table", "header": header, "rows": rows})
            continue

        # Blockquote > ...
        if stripped.startswith("> "):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"type": "quote", "text": " ".join(q_lines)})
            continue

        # Elenco puntato (- /   - )
        m_ul = re.match(r"^(\s*)-\s+(.+)$", line)
        if m_ul:
            indent_level = 1 if len(m_ul.group(1)) >= 2 else 0
            blocks.append({"type": "bullet", "indent": indent_level, "text": m_ul.group(2).strip()})
            i += 1
            continue

        # Elenco numerato (1. ...)
        m_ol = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if m_ol:
            blocks.append({"type": "numbered", "num": m_ol.group(1), "text": m_ol.group(2).strip()})
            i += 1
            continue

        # Paragrafo ordinario (preserva interruzioni di riga Markdown con due spazi finali)
        p_parts = [(stripped, line.endswith("  "))]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s == "---"
                or nxt_s.startswith("#")
                or nxt_s.startswith("|")
                or nxt_s.startswith("![")
                or nxt_s.startswith("$$")
                or nxt_s.startswith("> ")
                or re.match(r"^\s*-\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt_s)
            ):
                break
            p_parts.append((nxt_s, nxt.endswith("  ")))
            i += 1
        joined_p = ""
        for idx_p, (seg, hard_br) in enumerate(p_parts):
            joined_p += seg
            if idx_p < len(p_parts) - 1:
                joined_p += "\n" if hard_br else " "
        blocks.append({"type": "paragraph", "text": joined_p})

    return blocks


def build_pdf(md_path: Path, pdf_path: Path) -> None:
    """Esporta il report Markdown in PDF impaginato con ReportLab."""
    blocks = parse_markdown_blocks(md_path.read_text(encoding="utf-8"))
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    base = getSampleStyleSheet()
    navy = colors.HexColor("#1B365D")
    slate = colors.HexColor("#334155")
    light_bg = colors.HexColor("#F1F5F9")
    border_col = colors.HexColor("#CBD5E1")

    styles = {
        "h1": ParagraphStyle(
            "H1Custom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16.5,
            leading=20.5,
            textColor=navy,
            spaceBefore=0,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=navy,
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3Custom",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=slate,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.0,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
            textColor=colors.HexColor("#0F172A"),
        ),
        "bullet0": ParagraphStyle(
            "Bullet0",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.6,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=3.5,
            alignment=TA_JUSTIFY,
        ),
        "bullet1": ParagraphStyle(
            "Bullet1",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.8,
            leading=12.2,
            leftIndent=26,
            firstLineIndent=-9,
            spaceAfter=3.0,
            alignment=TA_JUSTIFY,
        ),
        "quote": ParagraphStyle(
            "QuoteCustom",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8.9,
            leading=12.5,
            leftIndent=12,
            rightIndent=10,
            spaceBefore=4,
            spaceAfter=6,
            textColor=slate,
        ),
        "math": ParagraphStyle(
            "MathCustom",
            parent=base["BodyText"],
            fontName="Helvetica-BoldOblique",
            fontSize=9.2,
            leading=13.0,
            alignment=TA_CENTER,
            spaceBefore=5,
            spaceAfter=6,
            textColor=navy,
        ),
        "caption": ParagraphStyle(
            "CaptionCustom",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11.0,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
            textColor=slate,
        ),
        "th": ParagraphStyle(
            "THCustom",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.3,
            leading=9.2,
            alignment=TA_LEFT,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "TDCustom",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.1,
            leading=9.0,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#0F172A"),
        ),
    }

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.7 * cm,
        title="Bologna Traffic Anomaly Detection — Report Tecnico",
        author="Sebastiano Cugnata",
        subject="Caso di studio operativo su dati aperti del Comune di Bologna (2024-2025)",
    )
    usable_width = A4[0] - doc.leftMargin - doc.rightMargin

    story: list[Any] = []
    fig_counter = 0

    for blk in blocks:
        btype = blk["type"]
        if btype == "hr":
            story.append(Spacer(1, 3))
            story.append(HRFlowable(width="100%", thickness=0.6, color=border_col))
            story.append(Spacer(1, 4))
        elif btype == "heading":
            lvl = min(3, blk["level"])
            markup = spans_to_rl_markup(tokenize_inline(blk["text"]))
            story.append(Paragraph(markup, styles[f"h{lvl}"]))
        elif btype == "paragraph":
            markup = spans_to_rl_markup(tokenize_inline(blk["text"]), code_size=8.4)
            story.append(Paragraph(markup, styles["body"]))
        elif btype == "quote":
            markup = spans_to_rl_markup(tokenize_inline(blk["text"]), code_size=8.2)
            story.append(Paragraph(markup, styles["quote"]))
        elif btype == "math":
            story.append(Paragraph(xml_escape(blk["text"]), styles["math"]))
        elif btype == "bullet":
            style_key = "bullet1" if blk["indent"] > 0 else "bullet0"
            bullet_char = "– " if blk["indent"] > 0 else "• "
            markup = bullet_char + spans_to_rl_markup(tokenize_inline(blk["text"]), code_size=8.2)
            story.append(Paragraph(markup, styles[style_key]))
        elif btype == "numbered":
            markup = f"<b>{blk['num']}.</b> " + spans_to_rl_markup(
                tokenize_inline(blk["text"]), code_size=8.2
            )
            story.append(Paragraph(markup, styles["bullet0"]))
        elif btype == "table":
            header = blk["header"]
            rows = blk["rows"]
            n_cols = len(header)
            # Riduce leggermente il font su tabelle molto larghe (>= 10 colonne)
            th_style = styles["th"]
            td_style = styles["td"]
            code_sz = 6.6
            if n_cols >= 10:
                th_style = ParagraphStyle("THWide", parent=styles["th"], fontSize=6.2, leading=7.8)
                td_style = ParagraphStyle("TDWide", parent=styles["td"], fontSize=6.1, leading=7.6)
                code_sz = 5.8

            data_rows = [
                [
                    Paragraph(
                        spans_to_rl_markup(
                            tokenize_inline(h), code_size=code_sz, code_color="#FFFFFF"
                        ),
                        th_style,
                    )
                    for h in header
                ]
            ]
            for r in rows:
                padded = (r + [""] * n_cols)[:n_cols]
                data_rows.append(
                    [
                        Paragraph(
                            spans_to_rl_markup(tokenize_inline(c), code_size=code_sz), td_style
                        )
                        for c in padded
                    ]
                )

            # Larghezze proporzionali al contenuto con pavimento minimo basato sull'intestazione
            # così colonne strette come "Gini", "Jacc." o "Leak" non spezzano mai le parole
            weights = []
            for j in range(n_cols):
                col_lens = [len(header[j])] + [len(r[j]) for r in rows if j < len(r)]
                longest_hdr_word = max((len(w) for w in header[j].split()), default=4)
                w = max(
                    float(longest_hdr_word) * 1.45,
                    min(42.0, float(sorted(col_lens)[int(0.8 * (len(col_lens) - 1))])),
                )
                weights.append(w**0.65)
            total_w = sum(weights)
            col_widths = [usable_width * (w / total_w) for w in weights]

            tbl = Table(data_rows, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), navy),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                        ("GRID", (0, 0), (-1, -1), 0.35, border_col),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
                    ]
                )
            )
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 6))
        elif btype == "image":
            img_path = (md_path.parent / blk["path"]).resolve()
            if not img_path.exists():
                raise FileNotFoundError(f"Immagine mancante referenziata nel report: {img_path}")
            fig_counter += 1
            with PILImage.open(img_path) as im:
                w_px, h_px = im.size
            max_w = usable_width
            max_h = 9.2 * cm
            scale = min(max_w / w_px, max_h / h_px)
            rl_img = RLImage(str(img_path), width=w_px * scale, height=h_px * scale)
            cap = Paragraph(
                f"<i>Figura {fig_counter} — {xml_escape(blk['caption'])}</i>",
                styles["caption"],
            )
            story.append(KeepTogether([Spacer(1, 4), rl_img, cap]))

    def _draw_chrome(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setStrokeColor(border_col)
        canvas.setLineWidth(0.5)
        canvas.line(
            doc_obj.leftMargin, A4[1] - 1.35 * cm, A4[0] - doc_obj.rightMargin, A4[1] - 1.35 * cm
        )
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(slate)
        canvas.drawString(
            doc_obj.leftMargin,
            A4[1] - 1.2 * cm,
            "Bologna Traffic Anomaly Detection — Caso di studio su dati aperti (2024–2025)",
        )
        canvas.drawRightString(
            A4[0] - doc_obj.rightMargin,
            A4[1] - 1.2 * cm,
            f"Pagina {doc_obj.page}",
        )
        canvas.line(doc_obj.leftMargin, 1.25 * cm, A4[0] - doc_obj.rightMargin, 1.25 * cm)
        canvas.drawString(
            doc_obj.leftMargin,
            0.85 * cm,
            "Pipeline offline riproducibile (seed=42) | Open Data Comune di Bologna & Open-Meteo",
        )
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)


def _append_docx_spans(paragraph: Any, spans: list[InlineSpan], *, font_size_pt: float) -> None:
    """Aggiunge span stilistici a un paragrafo python-docx senza backtick né asterischi."""
    for sp in spans:
        chunks = sp.text.split("\n")
        for c_idx, chunk in enumerate(chunks):
            if chunk:
                run = paragraph.add_run(chunk)
                run.bold = sp.bold
                run.italic = sp.italic
                if sp.code:
                    run.font.name = "Consolas"
                    run.font.size = Pt(max(7.0, font_size_pt - 0.7))
                    run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
                else:
                    run.font.name = "Calibri"
                    run.font.size = Pt(font_size_pt)
            if c_idx < len(chunks) - 1:
                paragraph.add_run().add_break()


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_table_borders(table: Any, color_hex: str = "CBD5E1") -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color_hex)
        borders.append(el)
    tbl_pr.append(borders)


def build_docx(md_path: Path, docx_path: Path) -> None:
    """Esporta il report Markdown in DOCX pulito (zero backtick, metadati valorizzati)."""
    blocks = parse_markdown_blocks(md_path.read_text(encoding="utf-8"))
    docx_path.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    # Metadati puliti (sostituisce il creator generico "python-docx" e la data 2013 di default)
    now_naive_utc = datetime.now(UTC).replace(tzinfo=None)
    props = doc.core_properties
    props.title = "Bologna Traffic Anomaly Detection — Report Tecnico"
    props.subject = "Caso di studio operativo su dati aperti del Comune di Bologna (2024-2025)"
    props.author = "Sebastiano Cugnata"
    props.created = now_naive_utc
    props.modified = now_naive_utc
    props.keywords = (
        "anomaly detection, traffico urbano, Bologna, LightGBM, serie temporali, Open Data"
    )
    props.comments = (
        "Generato automaticamente da scripts/export_report.py a partire da docs/technical_report.md"
    )

    for sec in doc.sections:
        sec.top_margin = Cm(1.8)
        sec.bottom_margin = Cm(1.8)
        sec.left_margin = Cm(1.8)
        sec.right_margin = Cm(1.8)

    navy_rgb = RGBColor(0x1B, 0x36, 0x5D)
    slate_rgb = RGBColor(0x33, 0x41, 0x55)
    fig_counter = 0

    for blk in blocks:
        btype = blk["type"]
        if btype == "hr":
            continue
        elif btype == "heading":
            lvl = min(3, blk["level"])
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(12 if lvl <= 2 else 8)
            p.paragraph_format.space_after = Pt(4)
            sz = {1: 16.0, 2: 12.5, 3: 10.5}[lvl]
            spans = [
                InlineSpan(s.text, bold=True, italic=s.italic, code=s.code)
                for s in tokenize_inline(blk["text"])
            ]
            _append_docx_spans(p, spans, font_size_pt=sz)
            for r in p.runs:
                r.font.color.rgb = navy_rgb if lvl <= 2 else slate_rgb
        elif btype == "paragraph":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(5)
            _append_docx_spans(p, tokenize_inline(blk["text"]), font_size_pt=9.5)
        elif btype == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.7)
            p.paragraph_format.space_after = Pt(5)
            spans = [
                InlineSpan(s.text, bold=s.bold, italic=True, code=s.code)
                for s in tokenize_inline(blk["text"])
            ]
            _append_docx_spans(p, spans, font_size_pt=9.2)
            for r in p.runs:
                r.font.color.rgb = slate_rgb
        elif btype == "math":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(blk["text"])
            r.bold = True
            r.italic = True
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.color.rgb = navy_rgb
        elif btype == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Cm(1.2 if blk["indent"] > 0 else 0.6)
            p.paragraph_format.space_after = Pt(3)
            _append_docx_spans(p, tokenize_inline(blk["text"]), font_size_pt=9.3)
        elif btype == "numbered":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            p.paragraph_format.space_after = Pt(3.5)
            r_num = p.add_run(f"{blk['num']}. ")
            r_num.bold = True
            r_num.font.name = "Calibri"
            r_num.font.size = Pt(9.3)
            _append_docx_spans(p, tokenize_inline(blk["text"]), font_size_pt=9.3)
        elif btype == "table":
            header = blk["header"]
            rows = blk["rows"]
            n_cols = len(header)
            tbl = doc.add_table(rows=1 + len(rows), cols=n_cols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_borders(tbl)
            f_sz = 7.2 if n_cols >= 10 else 8.2

            # Header row
            hdr_cells = tbl.rows[0].cells
            tr_pr = tbl.rows[0]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:tblHeader"))
            for j, h_text in enumerate(header):
                _set_cell_shading(hdr_cells[j], "1B365D")
                p = hdr_cells[j].paragraphs[0]
                p.paragraph_format.space_after = Pt(1)
                spans = [
                    InlineSpan(s.text, bold=True, italic=s.italic, code=s.code)
                    for s in tokenize_inline(h_text)
                ]
                _append_docx_spans(p, spans, font_size_pt=f_sz)
                for r in p.runs:
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

            for row_idx, r_vals in enumerate(rows, start=1):
                row_cells = tbl.rows[row_idx].cells
                padded = (r_vals + [""] * n_cols)[:n_cols]
                for j, val in enumerate(padded):
                    if row_idx % 2 == 0:
                        _set_cell_shading(row_cells[j], "F1F5F9")
                    p = row_cells[j].paragraphs[0]
                    p.paragraph_format.space_after = Pt(1)
                    _append_docx_spans(p, tokenize_inline(val), font_size_pt=f_sz)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif btype == "image":
            img_path = (md_path.parent / blk["path"]).resolve()
            if not img_path.exists():
                raise FileNotFoundError(f"Immagine mancante referenziata nel report: {img_path}")
            fig_counter += 1
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.keep_with_next = True
            p_img.paragraph_format.space_before = Pt(4)
            p_img.paragraph_format.space_after = Pt(2)
            p_img.add_run().add_picture(str(img_path), width=Cm(16.8))

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(6)
            r_cap = p_cap.add_run(f"Figura {fig_counter} — {blk['caption']}")
            r_cap.italic = True
            r_cap.font.name = "Calibri"
            r_cap.font.size = Pt(8.5)
            r_cap.font.color.rgb = slate_rgb

    doc.save(str(docx_path))


def verify_exports(pdf_path: Path, docx_path: Path) -> None:
    """Controlli automatici di integrità sui file PDF e DOCX generati."""
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        raise ValueError(f"PDF non valido o troppo piccolo: {pdf_path}")
    if not docx_path.exists() or docx_path.stat().st_size < 10_000:
        raise ValueError(f"DOCX non valido o troppo piccolo: {docx_path}")

    with zipfile.ZipFile(docx_path) as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        core_xml = zf.read("docProps/core.xml").decode("utf-8")
    if "`" in doc_xml:
        raise ValueError(f"Trovati {doc_xml.count('`')} backtick letterali in {docx_path}!")
    if "**" in doc_xml:
        raise ValueError(f"Trovati marcatori '**' letterali in {docx_path}!")
    if "python-docx" in core_xml:
        raise ValueError(f"Metadati DOCX ancora generici ('python-docx') in {docx_path}!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Esporta docs/technical_report.md in PDF e DOCX.")
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--docx", type=Path, default=DEFAULT_DOCX)
    args = parser.parse_args()

    build_pdf(args.md, args.pdf)
    build_docx(args.md, args.docx)
    verify_exports(args.pdf, args.docx)
    print(
        f"[OK] Esportati e verificati:\n"
        f"  PDF:  {args.pdf} ({args.pdf.stat().st_size / 1024:.1f} KB)\n"
        f"  DOCX: {args.docx} ({args.docx.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
