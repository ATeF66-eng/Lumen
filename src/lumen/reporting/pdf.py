"""Print a report as a PDF with its own fonts, so Arabic is joined, ordered, and the same on every computer."""

from __future__ import annotations

import logging
import unicodedata
from datetime import UTC
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import TableCellFillMode, TextEmphasis
from fpdf.fonts import FontFace

from lumen.reporting.layout import Layout, Table, arrange, own_direction
from lumen.reporting.snapshot import ReportSnapshot
from lumen.reporting.words import Language, word

_FONTS = Path(__file__).parent / "fonts"
_INK, _SOFT, _LINE, _HEAD, _BAND = (20, 37, 77), (90, 102, 130), (205, 218, 240), (228, 238, 255), (246, 249, 255)
_MARGIN = 12
#: Marks that keep the order of a date or a name. They are not printed.
_DIRECTIONS = "\u2066\u2067\u2068\u2069"


class _Paper(FPDF):
    """Pages with a foot that names the page and the report."""

    def __init__(self, layout: Layout, foot: str) -> None:
        super().__init__(orientation="landscape", format="A4")
        self._layout, self._foot = layout, foot
        self.add_font("Cairo", "", _FONTS / "Cairo-Regular.ttf")
        self.add_font("Cairo", "B", _FONTS / "Cairo-Bold.ttf")
        self.set_text_shaping(use_shaping_engine=True)
        self.set_margins(_MARGIN, _MARGIN)
        self.set_auto_page_break(True, margin=16)
        known = self.fonts["cairo"].cmap
        self._known = {chr(code) for code in known} | {"\n"}
        self.side = "R" if layout.rtl else "L"

    def clean(self, text: str) -> str:
        """Show a box for characters the font does not have, instead of nothing."""
        return "".join(
            char if char in self._known or char in _DIRECTIONS else " " if char.isspace()
            else "" if unicodedata.category(char).startswith("C") else "¤" for char in text)

    def footer(self) -> None:
        self.set_y(-11)
        self.set_font("Cairo", size=7)
        self.set_text_color(*_SOFT)
        # The number of pages is filled in later, so it must stay where it was measured.
        first = f"{{nb}} / {self.page_no()} {word('page', self._layout.language)}" if self._layout.rtl else (
            f"{word('page', self._layout.language)} {self.page_no()} / {{nb}}")
        self.cell(0, 5, self.clean(self._foot), align="L")
        self.set_y(-11)
        self.cell(0, 5, first, align="R")


def _widths(table: Table) -> tuple[int, ...]:
    """Give long texts more room, and every number enough."""
    found = []
    for column, header in enumerate(table.headers):
        texts = [row[column].text() for row in table.rows]
        longest = max([len(text) for text in texts] or [0])
        words = max([len(part) for text in (header, *texts) for part in text.split()] or [1])
        found.append(max(6, min(22, words + 2), min(70, longest) // 2 + 4))
    return tuple(found)


def make_pdf(snapshot: ReportSnapshot, language: Language = "en") -> bytes:
    """Return the file. Nothing is written to disk."""
    # The font library reports every table it leaves out while it makes the font smaller.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    layout = arrange(snapshot, language)
    pdf = _Paper(layout, f"Lumen · {word('fingerprint', language)} \u2066{snapshot.digest[:16]}\u2069")
    pdf.set_title(layout.title)
    pdf.set_creator("Lumen")
    pdf.set_lang("ar" if layout.rtl else "en")
    # The same report gives the same file.
    pdf.set_creation_date(snapshot.cutoff.astimezone(UTC))
    pdf.add_page()

    def line(text: str, size: float, *, bold: bool = False, color=_INK, space: float = 0, indent: float = 0) -> None:
        pdf.set_font("Cairo", "B" if bold else "", size)
        pdf.set_text_color(*color)
        pdf.set_x(_MARGIN)
        pdf.multi_cell(pdf.epw - indent, size * 0.62, pdf.clean(text), align=pdf.side, new_x="LMARGIN", new_y="NEXT")
        if space:
            pdf.ln(space)

    line(layout.title, 20, bold=True, space=1)
    for name, text in layout.head:
        line(f"{name}: {text}", 10)
    for text in layout.warnings:
        line(text, 10, bold=True)
    pdf.ln(2)

    for table in layout.tables:
        # A title never stands alone at the end of a page.
        if pdf.will_page_break(34 if table.rows else 18):
            pdf.add_page()
        line(table.title, 13, bold=True, space=1)
        if table.rows:
            _draw(pdf, table, layout.rtl)
            pdf.ln(1.5)
        elif table.headers and not table.notes:
            line(word("none", language), 9, color=_SOFT)
        for text in table.notes:
            line(text, 8.5, color=_SOFT)
        pdf.ln(3)
    line(word("details_note", language), 8.5, color=_SOFT)
    return bytes(pdf.output())


def _draw(pdf: _Paper, table: Table, rtl: bool) -> None:
    order = list(range(len(table.headers)))
    if rtl:
        # The first column is on the right, where reading begins.
        order.reverse()
    widths = _widths(table)
    aligns = tuple(
        ("RIGHT" if rtl else "LEFT") if all(row[column].kind == "text" and row[column].value is not None or (
            row[column].value is None) for row in table.rows) and any(
                row[column].kind == "text" and row[column].value is not None for row in table.rows) else "CENTER"
        for column in order)
    pdf.set_font("Cairo", size=8.5)
    pdf.set_text_color(*_INK)
    pdf.set_draw_color(*_LINE)
    with pdf.table(
        col_widths=tuple(widths[column] for column in order), text_align=aligns, line_height=5.2, padding=(0.8, 1.6),
        headings_style=FontFace(emphasis=TextEmphasis.B, color=_INK, fill_color=_HEAD), cell_fill_color=_BAND,
        cell_fill_mode=TableCellFillMode.ROWS, repeat_headings=1, num_heading_rows=1,
    ) as drawn:
        drawn.row([pdf.clean(table.headers[column]) for column in order])
        for row in table.rows:
            drawn.row([pdf.clean(own_direction(row[column].text())) for column in order])
