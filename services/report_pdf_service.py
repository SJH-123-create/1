from __future__ import annotations

import os
import re
from datetime import date, datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    LongTable,
    PageTemplate,
    Paragraph,
    Spacer,
    TableStyle,
)
from reportlab.platypus.flowables import HRFlowable


PDF_MIME_TYPE = "application/pdf"
PDF_FONT_FAMILY = "ProjectChineseFont"
PDF_FONT_BOLD = "ProjectChineseFontBold"

_REGULAR_FONT_CANDIDATES = (
    "C:/Windows/Fonts/Deng.ttf",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/msyh.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)
_BOLD_FONT_CANDIDATES = (
    "C:/Windows/Fonts/Dengb.ttf",
    "C:/Windows/Fonts/msyhbd.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
)

_TEXT_COLOR = colors.HexColor("#24313D")
_MUTED_COLOR = colors.HexColor("#5D6975")
_ACCENT_COLOR = colors.HexColor("#245B7A")
_GRID_COLOR = colors.HexColor("#C8D2DA")
_HEADER_BG = colors.HexColor("#E7F0F5")
_ALT_ROW_BG = colors.HexColor("#F7F9FB")


class ReportPDFError(RuntimeError):
    """Raised when an analysis report cannot be rendered as a downloadable PDF."""


def _font_candidates(configured: str | None) -> list[Path]:
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend(Path(item) for item in _REGULAR_FONT_CANDIDATES)
    return candidates


def _try_register_font(font_name: str, candidates: list[Path]) -> str | None:
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            font = TTFont(font_name, str(candidate))
            pdfmetrics.registerFont(font)
        except Exception:
            continue
        return font_name
    return None


@lru_cache(maxsize=1)
def _register_chinese_fonts() -> tuple[str, str]:
    regular_name = _try_register_font(
        PDF_FONT_FAMILY, _font_candidates(os.getenv("REPORT_PDF_FONT_PATH"))
    )
    if regular_name is None:
        raise ReportPDFError(
            "未找到可用于嵌入 PDF 的中文字体。请安装中文字体，或通过 "
            "REPORT_PDF_FONT_PATH 指定 .ttf 字体文件。"
        )

    bold_candidates = _font_candidates(os.getenv("REPORT_PDF_FONT_BOLD_PATH"))
    bold_name = _try_register_font(PDF_FONT_BOLD, bold_candidates)
    if bold_name is None:
        bold_name = regular_name

    pdfmetrics.registerFontFamily(
        PDF_FONT_FAMILY,
        normal=regular_name,
        bold=bold_name,
        italic=regular_name,
        boldItalic=bold_name,
    )
    return regular_name, bold_name


def build_report_pdf_filename(generated_at: date | datetime | None = None) -> str:
    report_date = generated_at.date() if isinstance(generated_at, datetime) else generated_at
    report_date = report_date or date.today()
    return f"经营分析报告_{report_date.isoformat()}.pdf"


def _inline_markup(text: str, font_name: str) -> str:
    rendered = escape(text.strip())
    rendered = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda match: _link_markup(match.group(1), match.group(2), font_name),
        rendered,
    )
    rendered = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", rendered)
    rendered = re.sub(r"__(.+?)__", r"<b>\1</b>", rendered)
    rendered = re.sub(
        r"`([^`]+)`",
        lambda match: f'<font name="{font_name}" color="#245B7A">{match.group(1)}</font>',
        rendered,
    )
    return rendered.replace("\n", "<br/>")


def _link_markup(label: str, url: str, font_name: str) -> str:
    normalized = url.strip()
    if normalized.startswith(("http://", "https://")):
        safe_url = escape(normalized, {'"': "&quot;"})
        return f'<link href="{safe_url}" color="#245B7A">{label}</link>'
    return f'<font name="{font_name}">{label}</font>'


def _styles(font_name: str, bold_name: str) -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            fontName=bold_name,
            fontSize=20,
            leading=28,
            alignment=TA_CENTER,
            textColor=_TEXT_COLOR,
            spaceAfter=5 * mm,
            wordWrap="CJK",
        ),
        "meta": ParagraphStyle(
            "ReportMeta",
            fontName=font_name,
            fontSize=9.2,
            leading=14,
            alignment=TA_CENTER,
            textColor=_MUTED_COLOR,
            wordWrap="CJK",
        ),
        "question": ParagraphStyle(
            "ReportQuestion",
            fontName=font_name,
            fontSize=9.2,
            leading=14,
            alignment=TA_LEFT,
            textColor=_MUTED_COLOR,
            spaceBefore=2 * mm,
            wordWrap="CJK",
        ),
        "h1": ParagraphStyle(
            "ReportH1",
            fontName=bold_name,
            fontSize=15,
            leading=21,
            textColor=_ACCENT_COLOR,
            spaceBefore=5 * mm,
            spaceAfter=2.5 * mm,
            wordWrap="CJK",
        ),
        "h2": ParagraphStyle(
            "ReportH2",
            fontName=bold_name,
            fontSize=13,
            leading=19,
            textColor=_ACCENT_COLOR,
            spaceBefore=4 * mm,
            spaceAfter=2 * mm,
            keepWithNext=True,
            wordWrap="CJK",
        ),
        "h3": ParagraphStyle(
            "ReportH3",
            fontName=bold_name,
            fontSize=11,
            leading=17,
            textColor=_TEXT_COLOR,
            spaceBefore=3 * mm,
            spaceAfter=1.5 * mm,
            keepWithNext=True,
            wordWrap="CJK",
        ),
        "h4": ParagraphStyle(
            "ReportH4",
            fontName=bold_name,
            fontSize=10.4,
            leading=15.5,
            textColor=_TEXT_COLOR,
            spaceBefore=2.4 * mm,
            spaceAfter=1.2 * mm,
            keepWithNext=True,
            wordWrap="CJK",
        ),
        "h5": ParagraphStyle(
            "ReportH5",
            fontName=bold_name,
            fontSize=9.8,
            leading=14.5,
            textColor=_MUTED_COLOR,
            spaceBefore=2 * mm,
            spaceAfter=1 * mm,
            keepWithNext=True,
            wordWrap="CJK",
        ),
        "h6": ParagraphStyle(
            "ReportH6",
            fontName=bold_name,
            fontSize=9.3,
            leading=14,
            textColor=_MUTED_COLOR,
            spaceBefore=1.8 * mm,
            spaceAfter=0.8 * mm,
            keepWithNext=True,
            wordWrap="CJK",
        ),
        "body": ParagraphStyle(
            "ReportBody",
            fontName=font_name,
            fontSize=10,
            leading=16,
            textColor=_TEXT_COLOR,
            spaceAfter=2.5 * mm,
            wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "ReportBullet",
            fontName=font_name,
            bulletFontName=bold_name,
            fontSize=10,
            leading=16,
            leftIndent=5 * mm,
            firstLineIndent=-3.6 * mm,
            bulletIndent=0,
            textColor=_TEXT_COLOR,
            spaceAfter=1.6 * mm,
            wordWrap="CJK",
        ),
        "quote": ParagraphStyle(
            "ReportQuote",
            fontName=font_name,
            fontSize=9.6,
            leading=15,
            leftIndent=5 * mm,
            rightIndent=4 * mm,
            textColor=_MUTED_COLOR,
            spaceAfter=2 * mm,
            wordWrap="CJK",
        ),
        "code": ParagraphStyle(
            "ReportCode",
            fontName=font_name,
            fontSize=8.2,
            leading=12,
            leftIndent=3 * mm,
            rightIndent=3 * mm,
            backColor=colors.HexColor("#F2F4F6"),
            borderColor=_GRID_COLOR,
            borderWidth=0.5,
            borderPadding=5,
            textColor=_TEXT_COLOR,
            spaceAfter=2.5 * mm,
            wordWrap="CJK",
        ),
        "cell": ParagraphStyle(
            "ReportCell",
            fontName=font_name,
            fontSize=8.6,
            leading=12.2,
            textColor=_TEXT_COLOR,
            wordWrap="CJK",
        ),
        "cell_header": ParagraphStyle(
            "ReportCellHeader",
            fontName=bold_name,
            fontSize=8.8,
            leading=12.5,
            textColor=_TEXT_COLOR,
            wordWrap="CJK",
        ),
    }


def _flush_paragraph(lines: list[str], blocks: list[tuple[str, object]]) -> None:
    if not lines:
        return
    paragraph = " ".join(line.strip() for line in lines if line.strip())
    if paragraph:
        blocks.append(("paragraph", paragraph))
    lines.clear()


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_table_separator(line: str) -> bool:
    cells = _split_table_row(line)
    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) is not None for cell in cells
    )


def _parse_markdown_blocks(report_text: str) -> list[tuple[str, object]]:
    lines = report_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[str, object]] = []
    paragraph_lines: list[str] = []
    index = 0
    in_code = False
    code_lines: list[str] = []

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                blocks.append(("code", "\n".join(code_lines)))
                code_lines.clear()
                in_code = False
            else:
                _flush_paragraph(paragraph_lines, blocks)
                in_code = True
            index += 1
            continue

        if in_code:
            code_lines.append(line)
            index += 1
            continue

        if not stripped:
            _flush_paragraph(paragraph_lines, blocks)
            index += 1
            continue

        if (
            "|" in line
            and index + 1 < len(lines)
            and "|" in lines[index + 1]
            and _is_table_separator(lines[index + 1])
        ):
            _flush_paragraph(paragraph_lines, blocks)
            header = _split_table_row(line)
            index += 2
            rows: list[list[str]] = []
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(_split_table_row(lines[index]))
                index += 1
            blocks.append(("table", (header, rows)))
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            _flush_paragraph(paragraph_lines, blocks)
            level = len(heading_match.group(1))
            blocks.append((f"h{level}", heading_match.group(2).strip()))
            index += 1
            continue

        if re.fullmatch(r"(?:[-*_]\s*){3,}", stripped):
            _flush_paragraph(paragraph_lines, blocks)
            blocks.append(("rule", None))
            index += 1
            continue

        bullet_match = re.match(r"^\s*[-*+]\s+(.+)$", line)
        if bullet_match:
            _flush_paragraph(paragraph_lines, blocks)
            blocks.append(("bullet", bullet_match.group(1).strip()))
            index += 1
            continue

        numbered_match = re.match(r"^\s*(\d+)[.)]\s+(.+)$", line)
        if numbered_match:
            _flush_paragraph(paragraph_lines, blocks)
            blocks.append(
                ("numbered", (numbered_match.group(1), numbered_match.group(2).strip()))
            )
            index += 1
            continue

        quote_match = re.match(r"^\s*>\s?(.*)$", line)
        if quote_match:
            _flush_paragraph(paragraph_lines, blocks)
            blocks.append(("quote", quote_match.group(1).strip()))
            index += 1
            continue

        paragraph_lines.append(line)
        index += 1

    if in_code:
        blocks.append(("code", "\n".join(code_lines)))
    _flush_paragraph(paragraph_lines, blocks)
    return blocks


def _split_long_text(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    delimiters = "\n。；;，,. "
    while len(rest) > limit:
        window = rest[:limit]
        split_at = max(window.rfind(delimiter) for delimiter in delimiters)
        if split_at < limit // 3:
            split_at = limit - 1
        chunks.append(rest[: split_at + 1].strip())
        rest = rest[split_at + 1 :].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


def _build_table(
    header: list[str],
    rows: list[list[str]],
    *,
    available_width: float,
    styles: dict[str, ParagraphStyle],
    font_name: str,
) -> LongTable:
    column_count = max([len(header), *(len(row) for row in rows)], default=1)
    normalized_header = (header + [""] * column_count)[:column_count]
    normalized_rows = [
        (row + [""] * column_count)[:column_count]
        for row in rows
        if any(cell.strip() for cell in row)
    ]

    raw_lengths = [
        max(
            [len(normalized_header[column])]
            + [len(row[column]) for row in normalized_rows]
        )
        for column in range(column_count)
    ]
    weights = [max(5.0, min(42.0, length ** 0.62)) for length in raw_lengths]
    weight_sum = sum(weights)
    column_widths = [available_width * weight / weight_sum for weight in weights]
    minimum_width = min(24 * mm, available_width / column_count)
    column_widths = [max(minimum_width, width) for width in column_widths]
    scale = available_width / sum(column_widths)
    column_widths = [width * scale for width in column_widths]

    chunk_limits = [
        max(32, int((width / 9.0) * 20)) for width in column_widths
    ]

    def cell_paragraph(value: str, *, is_header: bool = False) -> Paragraph:
        style = styles["cell_header"] if is_header else styles["cell"]
        return Paragraph(_inline_markup(value or "—", font_name), style)

    rendered_rows: list[list[Paragraph]] = []
    rendered_rows.append(
        [cell_paragraph(value, is_header=True) for value in normalized_header]
    )

    for row in normalized_rows:
        split_cells = [
            _split_long_text(row[column] or "—", chunk_limits[column])
            for column in range(column_count)
        ]
        chunk_count = max(len(cell) for cell in split_cells)
        for chunk_index in range(chunk_count):
            rendered_rows.append(
                [
                    cell_paragraph(
                        split_cells[column][chunk_index]
                        if chunk_index < len(split_cells[column])
                        else ""
                    )
                    for column in range(column_count)
                ]
            )

    table = LongTable(
        rendered_rows,
        colWidths=column_widths,
        repeatRows=1,
        hAlign="LEFT",
        splitByRow=1,
    )
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.45, _GRID_COLOR),
        ("BACKGROUND", (0, 0), (-1, 0), _HEADER_BG),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_index in range(2, len(rendered_rows), 2):
        commands.append(("BACKGROUND", (0, row_index), (-1, row_index), _ALT_ROW_BG))
    table.setStyle(TableStyle(commands))
    return table


def generate_analysis_report_pdf(
    report_text: str,
    *,
    generated_at: date | datetime | None = None,
    analysis_question: str | None = None,
) -> bytes:
    if not isinstance(report_text, str) or not report_text.strip():
        raise ReportPDFError("没有可导出的报告内容。")

    font_name, bold_name = _register_chinese_fonts()
    styles = _styles(font_name, bold_name)
    blocks = _parse_markdown_blocks(report_text.strip())
    report_title = next(
        (str(value).strip() for block_type, value in blocks if block_type == "h1" and str(value).strip()),
        "经营分析报告",
    )

    output = BytesIO()
    page_width, page_height = A4
    left_margin = 18 * mm
    right_margin = 18 * mm
    top_margin = 20 * mm
    bottom_margin = 21 * mm
    frame = Frame(
        left_margin,
        bottom_margin,
        page_width - left_margin - right_margin,
        page_height - top_margin - bottom_margin,
        id="report_frame",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )

    def draw_page(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(_GRID_COLOR)
        canvas.setLineWidth(0.45)
        canvas.line(left_margin, 14.5 * mm, page_width - right_margin, 14.5 * mm)
        canvas.setFont(font_name, 8.5)
        canvas.setFillColor(_MUTED_COLOR)
        canvas.drawRightString(
            page_width - right_margin,
            10.5 * mm,
            f"第 {doc.page} 页",
        )
        canvas.restoreState()

    document = BaseDocTemplate(
        output,
        pagesize=A4,
        leftMargin=left_margin,
        rightMargin=right_margin,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
        title=report_title,
        author="全渠道电商商品运营 AI Agent",
        subject="Agent 生成的经营分析报告",
    )
    document.addPageTemplates(
        [PageTemplate(id="report", frames=[frame], onPage=draw_page)]
    )

    story: list[object] = []

    for block_type, value in blocks:
        if block_type == "paragraph":
            story.append(Paragraph(_inline_markup(str(value), font_name), styles["body"]))
        elif block_type in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            story.append(
                Paragraph(
                    _inline_markup(str(value), font_name),
                    styles[block_type],
                )
            )
        elif block_type == "bullet":
            story.append(
                Paragraph(
                    _inline_markup(str(value), font_name),
                    styles["bullet"],
                    bulletText="•",
                )
            )
        elif block_type == "numbered":
            number, text = value  # type: ignore[misc]
            story.append(
                Paragraph(
                    _inline_markup(str(text), font_name),
                    styles["bullet"],
                    bulletText=f"{number}.",
                )
            )
        elif block_type == "quote":
            story.append(Paragraph(_inline_markup(str(value), font_name), styles["quote"]))
        elif block_type == "code":
            story.append(Paragraph(_inline_markup(str(value), font_name), styles["code"]))
        elif block_type == "rule":
            story.append(
                HRFlowable(
                    width="100%",
                    thickness=0.5,
                    color=_GRID_COLOR,
                    spaceBefore=1 * mm,
                    spaceAfter=2 * mm,
                )
            )
        elif block_type == "table":
            header, rows = value  # type: ignore[misc]
            story.append(
                _build_table(
                    header,
                    rows,
                    available_width=frame._width,
                    styles=styles,
                    font_name=font_name,
                )
            )
            story.append(Spacer(1, 3 * mm))

    if not story:
        story.append(Paragraph(str(report_text.strip()), styles["body"]))

    try:
        document.build(story)
    except Exception as exc:
        raise ReportPDFError(f"PDF 生成失败：{exc}") from exc

    pdf_bytes = output.getvalue()
    if not pdf_bytes.startswith(b"%PDF"):
        raise ReportPDFError("PDF 生成失败：输出文件格式无效。")
    return pdf_bytes
