"""Find the texts people see, by reading the code. Used to check that nothing visible was forgotten in the translation."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

#: Calls that show their texts, and which arguments are texts: positions, then names.
_SHOWN: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    **dict.fromkeys((
        "markdown", "write", "caption", "text", "title", "header", "subheader", "info", "warning", "error", "success", "toast",
        "spinner", "expander", "popover", "dialog", "button", "form_submit_button", "download_button", "link_button", "checkbox",
        "toggle", "radio", "selectbox", "multiselect", "slider", "select_slider", "text_input", "text_area", "number_input",
        "date_input", "time_input", "file_uploader", "segmented_control", "pills", "data_editor", "metric", "tabs", "status",
        "progress", "camera_input", "chat_input", "page_link", "NumberColumn", "TextColumn", "CheckboxColumn", "Column",
    ), ((0, 1), ("label", "help", "placeholder", "text", "description", "body", "caption"))),
    "page_link": ((), ("label", "help")), "panel": ((0,), ("title", "eyebrow", "description")),
    "empty_state": ((0, 1), ("title", "description")), "KpiCard": ((0,), ("label", "context", "tone_label", "unavailable_reason")),
    "kpi_card": ((0,), ("label", "context")), "status_indicator": ((0,), ("label", "detail")),
    "render_page_header": ((0, 1), ("title", "purpose", "eyebrow", "status_label", "notice")),
    "render_standard_section": ((0, 1), ("title", "description", "eyebrow", "empty_title", "empty_message")),
    "PageDefinition": ((), ("title", "purpose", "group")), "data_table": ((), ("empty_title", "empty_description", "alt")),
    "t": ((0,), ()), "hit": ((0,), ()), "Card": ((1,), ()), "Step": ((2, 3), ("title", "text")),
}
#: Names of variables whose values are shown, such as labels of states.
_NAMED = re.compile(r"(LABELS|_REASONS|REASONS|_STATUS|_STATES|_KINDS|HINTS|_NEEDS|_WORDS|_TEXT|TITLES|_NAMES|_UNITS|NOTICE)$")
#: What the heading of a column looks like. Keys of data are written small. The other ones belong to requests and answers of a server.
_HEADING = re.compile(r"[A-Z][a-z]+( [A-Za-z()/-]+)*")
_NO_HEADING = {"Authorization", "Cookie", "Origin", "Host", "Accept", "Location", "Range"}
#: A sentence or a phrase, and no pattern, style, or question to the database.
_PHRASE = re.compile(r"[A-Z][^\n\\|^$<>=;]*[A-Za-z] [A-Za-z][^\n\\|^$<>=;]*")


def _template(node: ast.expr) -> str | None:
    """Return a text, with ``{}`` for each part that is only known while running."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _template(node.left), _template(node.right)
        return None if left is None or right is None else left + right
    return None


def _texts(node: ast.expr) -> Iterator[str]:
    if isinstance(node, ast.IfExp):
        yield from _texts(node.body)
        yield from _texts(node.orelse)
    elif isinstance(node, ast.List | ast.Tuple):
        for item in node.elts:
            yield from _texts(item)
    elif (text := _template(node)) is not None:
        yield text


def visible(text: str) -> bool:
    """Whether there are words to translate, and not only names, codes, or marks."""
    plain = re.sub(r"`[^`]*`|<[^>]*>|\{\}|:material/\w+:|https?://\S+", " ", text)
    return bool(re.search(r"[A-Za-z]{2,}", plain)) and not re.fullmatch(r"[a-z0-9_./-]+", text.strip()) and "{%" not in text


def _in_tables(tree: ast.Module) -> Iterator[tuple[str, int]]:
    """Return the headings of tables, words in their cells, and the phrases that a module keeps in a table of its own."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values, strict=True):
            if isinstance(key, ast.Constant) and isinstance(key.value, str) and _HEADING.fullmatch(key.value) and key.value not in _NO_HEADING:
                yield key.value, node.lineno
                yield from ((text, node.lineno) for text in _texts(value) if "{}" not in text)
    for node in tree.body:
        if isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Dict | ast.List | ast.Tuple):
            for item in ast.walk(node.value):
                if isinstance(item, ast.expr) and (text := _template(item)) and _PHRASE.fullmatch(text):
                    yield text, item.lineno


def texts_of(path: Path) -> dict[str, int]:
    """Return each visible text of a file with its first line."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {text: line for text, line in _in_tables(tree) if visible(text)}
    for node in ast.walk(tree):
        candidates: list[ast.expr] = []
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
            if name not in _SHOWN:
                continue
            places, names = _SHOWN[name]
            candidates += [node.args[index] for index in places if index < len(node.args)]
            candidates += [item.value for item in node.keywords if item.arg in names]
        elif isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Dict | ast.Constant | ast.JoinedStr | ast.BinOp):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(item, ast.Name) and _NAMED.search(item.id) for item in targets):
                continue
            candidates += list(node.value.values) if isinstance(node.value, ast.Dict) else [node.value]
        for candidate in candidates:
            for text in _texts(candidate):
                if visible(text):
                    found.setdefault(text, node.lineno)
    return found


__all__ = ["texts_of", "visible"]
