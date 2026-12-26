"""Make a file from a snapshot. The libraries load on first use, so the public demo does not need them."""

from __future__ import annotations

from typing import Literal

from lumen.reporting.snapshot import ReportSnapshot
from lumen.reporting.words import Language

ReportFormat = Literal["pdf", "xlsx"]


def export(snapshot: ReportSnapshot, kind: ReportFormat, language: Language = "en") -> bytes:
    """Return the bytes of a file. Check the account with ``check_report`` first. Nothing is written to disk."""
    if kind == "pdf":
        from lumen.reporting.pdf import make_pdf

        return make_pdf(snapshot, language)
    from lumen.reporting.xlsx import make_xlsx

    return make_xlsx(snapshot, language)
