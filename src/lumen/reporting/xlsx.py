"""Write a report as an Excel file with real numbers and dates. Texts stay texts, whatever they look like."""

from __future__ import annotations

import re
from datetime import datetime
from io import BytesIO

import xlsxwriter

from lumen.reporting.layout import Cell, Table, arrange, width_hint
from lumen.reporting.snapshot import ReportSnapshot
from lumen.reporting.words import Language, word

#: Characters XML does not allow. A name with one of them would make the file unreadable.
_FORBIDDEN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff\ud800-\udfff]")
_SHEET_FORBIDDEN = re.compile(r"[\[\]:*?/\\']")
_LONGEST = 32_000


def _safe(text: str) -> str:
    return _FORBIDDEN.sub("\ufffd", text)[:_LONGEST]


def make_xlsx(snapshot: ReportSnapshot, language: Language = "en") -> bytes:
    """Return the file. Nothing is written to disk."""
    layout, output = arrange(snapshot, language), BytesIO()
    # Without these options a camera named "=1+1" or "http://..." would become a formula or a link.
    book = xlsxwriter.Workbook(output, {
        "in_memory": True, "strings_to_formulas": False, "strings_to_urls": False, "strings_to_numbers": False,
        "remove_timezone": True})
    book.set_properties({"title": layout.title, "comments": f"Lumen {snapshot.digest[:16]}"})
    base = {"font_name": "Arial", "valign": "top", "reading_order": 2 if layout.rtl else 1}
    kinds = {
        "text": book.add_format({**base, "text_wrap": True, "num_format": "@"}), "count": book.add_format({**base, "num_format": "#,##0"}),
        "number": book.add_format({**base, "num_format": "#,##0.00"}), "share": book.add_format({**base, "num_format": "0.0%"}),
        "time": book.add_format({**base, "num_format": "yyyy-mm-dd hh:mm:ss"}),
    }
    title = book.add_format({**base, "bold": True, "font_size": 16})
    label = book.add_format({**base, "bold": True})
    header = book.add_format({**base, "bold": True, "text_wrap": True, "bg_color": "#E4EEFF", "border": 1, "border_color": "#A9CBFF"})
    note = book.add_format({**base, "italic": True, "font_color": "#66728F"})
    used: set[str] = set()

    def sheet(name: str):
        clean = _SHEET_FORBIDDEN.sub(" ", name)[:31].strip() or "Sheet"
        while clean.casefold() in used:
            clean = f"{clean[:28]} {len(used)}"
        used.add(clean.casefold())
        page = book.add_worksheet(clean)
        page.set_paper(9)
        page.set_landscape()
        page.fit_to_pages(1, 0)
        if layout.rtl:
            page.right_to_left()
        return page

    def put(page, row: int, column: int, cell: Cell) -> None:
        if cell.value is None:
            page.write_string(row, column, "–", kinds["text"])
        elif isinstance(cell.value, datetime):
            page.write_datetime(row, column, cell.value, kinds["time"])
        elif isinstance(cell.value, int | float) and cell.kind != "text":
            page.write_number(row, column, cell.value, kinds[cell.kind])
        else:
            page.write_string(row, column, _safe(str(cell.value)), kinds["text"])

    def table(page, item: Table, row: int, *, filters: bool) -> int:
        """Write one table and return the next free row."""
        for column, text in enumerate(item.headers):
            page.write_string(row, column, _safe(text), header)
        for offset, cells in enumerate(item.rows, 1):
            for column, cell in enumerate(cells):
                put(page, row + offset, column, cell)
        if filters and item.headers:
            page.autofilter(row, 0, row + max(1, len(item.rows)), len(item.headers) - 1)
        row += len(item.rows) + (2 if item.headers else 0)
        for text in item.notes:
            page.write_string(row, 0, _safe(text), note)
            row += 1
        return row

    first = sheet(word("summary", language))
    first.write_string(0, 0, layout.title, title)
    row = 2
    for name, text in layout.head:
        first.write_string(row, 0, _safe(name), label)
        first.write_string(row, 1, _safe(text), kinds["text"])
        row += 1
    for text in layout.warnings:
        first.write_string(row, 0, _safe(text), note)
        row += 1
    first.set_column(0, 0, 34)
    first.set_column(1, 2, 24)
    row = table(first, layout.tables[0], row + 1, filters=False)
    first.write_string(row + 1, 0, f"{word('fingerprint', language)}: {snapshot.digest}", note)

    def own_sheet(item: Table) -> None:
        page = sheet(item.title)
        for column in range(len(item.headers)):
            page.set_column(column, column, max(10, min(50, width_hint(item, column) + 3)))
        table(page, item, 0, filters=True)
        page.freeze_panes(1, 0)
        page.repeat_rows(0)

    more = []
    for item in layout.tables[1:]:
        if item.key in {"by_type", "by_camera", "by_place"}:
            own_sheet(item)
        elif item.key not in {"excluded", "definitions"}:
            more.append(item)
    own_sheet(layout.details)
    page, row = sheet(word("more", language)), 0
    page.set_column(0, 0, 44)
    page.set_column(1, 4, 20)
    for item in more:
        page.write_string(row, 0, _safe(item.title), label)
        row = table(page, item, row + 1, filters=False) + 1
    for item in layout.tables:
        if item.key in {"excluded", "definitions"}:
            own_sheet(item)
    book.close()
    return output.getvalue()
