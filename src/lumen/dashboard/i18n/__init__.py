"""Show the dashboard in Arabic. English is the source, and a text without a translation stays English.

Pages keep writing English. Everything they show leaves through one door, the message to the browser, and is translated there:
labels, help, notices, empty states, table heads, names for screen readers. So no page needs to know about languages, and what is
stored, compared, or sent to other programs is never touched. The keys of the catalog are the English texts. A part that is only
known while running is written as ``{}``.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache, wraps
from html import escape, unescape
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner_utils.script_run_context import (
    ScriptRunContext,
    get_script_run_ctx,
)

from lumen.reporting.words import WORDS

Language = Literal["en", "ar"]
_CATALOG = Path(__file__).with_name("ar.json")
#: Fields of Streamlit's messages that hold words for people. Values, keys, addresses, and code are in others.
_FIELDS = frozenset({"label", "body", "help", "placeholder", "title", "caption", "captions", "page_name", "section_header", "sections", "text", "unit"})
_SKIP = frozenset({"code", "json", "imgs", "video", "audio", "iframe", "bidi_component", "component_instance", "id", "arrow_data_frame"})
_OPTION_WIDGETS = ("selectbox", "multiselect", "radio", "select_slider", "segmented_control", "pills")
#: Table columns whose cells are names or numbers of the site. They are shown as they are.
_NAMES = re.compile(r"camera|zone|\bid\b|name|note|by$|user|account|model|file|recording|\bactor\b|place|location|worker", re.IGNORECASE)
_LRI, _FSI, _PDI = "\u2066", "\u2068", "\u2069"
_MOST_SESSIONS = 2000
_sessions: OrderedDict[str, Language] = OrderedDict()
_lock = Lock()


# ---------- The catalog ----------


@lru_cache(maxsize=1)
def catalog() -> dict[str, str | list[str]]:
    """Return English text → Arabic text. A list holds the forms for one, two, 3 to 10, and more."""
    # The reports already have reviewed words for kinds, states, and measures.
    found: dict[str, str | list[str]] = {re.sub(r"\{\w+\}", "{}", english): re.sub(r"\{\w+\}", "{}", arabic) for english, arabic in WORDS.values()}
    if _CATALOG.is_file():
        found.update(json.loads(_CATALOG.read_text(encoding="utf-8")))
    return found


@lru_cache(maxsize=1)
def _templates() -> list[tuple[str, re.Pattern[str], str]]:
    """Return the texts with open parts, the most exact first."""
    found = []
    for key in catalog():
        if "{}" not in key:
            continue
        pieces = key.split("{}")
        pattern = re.compile("(.*?)".join(map(re.escape, pieces)), re.DOTALL)
        found.append((max(pieces, key=len), pattern, key))
    return sorted(found, key=lambda item: -len(item[2].replace("{}", "")))


def plural(count: float, forms: list[str]) -> str:
    """Choose the Arabic form: one, two, 3 to 10, and all others. 103 is counted like 3."""
    if count == 1:
        return forms[0]
    if count == 2:
        return forms[1]
    return forms[2] if count == int(count) and 3 <= int(count) % 100 <= 10 else forms[3]


def _number(text: str) -> float:
    try:
        return float(text.replace(",", "").strip("*"))
    except ValueError:
        return 0


def _isolated(text: str) -> str:
    """Keep the inner order of times, paths, and codes inside an Arabic sentence."""
    if not re.search(r"[A-Za-z0-9]", text) or re.fullmatch(r"\d+", text) or text.startswith((_LRI, _FSI)):
        return text
    # Marks that make text bold stay outside, or they would not work.
    lead, inner, tail = re.fullmatch(r"([*_`]*)(.*?)([*_`]*)", text, re.DOTALL).groups()  # type: ignore[union-attr]
    return f"{lead}{_LRI if re.fullmatch(r'[0-9 :.,/%+–-]+', inner) else _FSI}{inner}{_PDI}{tail}"


def _fill(value: str | list[str], parts: tuple[str, ...]) -> str:
    shown = [_isolated(_arabic(part) or part) for part in parts]
    text = plural(_number(parts[0]) if parts else 0, value) if isinstance(value, list) else value
    order = iter(shown)
    return re.sub(r"\{(\d*)\}", lambda found: shown[int(found[1])] if found[1] else next(order, ""), text)


@lru_cache(maxsize=16_384)
def _arabic(text: str) -> str | None:
    """Translate one text, or return ``None``."""
    known = catalog()
    if (value := known.get(text)) is not None and "{}" not in text:
        return value if isinstance(value, str) else value[3]
    core = text.strip()
    if not core or not re.search(r"[A-Za-z]", core):
        return None
    if core != text:
        inner = _arabic(core)
        return None if inner is None else text.replace(core, inner, 1)
    for longest, pattern, key in _templates():
        if longest in text and (found := pattern.fullmatch(text)):
            return _fill(known[key], found.groups())
    # A colored label, such as ``:red-badge[:material/lock: Pending review]``.
    if found := re.fullmatch(r"(:[\w-]+\[(?::material/\w+:)?\s*)(.+)(\])", text, re.DOTALL):
        inner = _arabic(found[2])
        return None if inner is None else f"{found[1]}{inner}{found[3]}"
    # A heading, a list item, or bold text around something known.
    if (found := re.fullmatch(r"(\s*(?:[-*#>]+\s+|\d+\.\s+)|[▸⚠️]+\s*)(.+)", text, re.DOTALL)) or (
            found := re.fullmatch(r"(\*\*|__|_|`)(.+)\1", text, re.DOTALL)):
        inner = _arabic(found[2])
        if inner is not None:
            return f"{found[1]}{inner}{found[1] if found[1].strip() in {'**', '__', '_', '`'} else ''}"
    for split in ("\n", " · ", "; "):
        if split in text:
            return _pieces(text.split(split), split)
    parts = re.split(r"(?<=[.!?:]) +(?=\S)", text)
    return _pieces(parts, " ") if len(parts) > 1 else None


def _pieces(parts: list[str], glue: str) -> str | None:
    done = [_arabic(part) for part in parts]
    if all(item is None for item in done):
        return None
    return glue.join(_isolated(part) if item is None else item for part, item in zip(parts, done, strict=True))


def translate(text: str, language: Language) -> str:
    """Return a text in a language. Without a translation it stays as it is, which is English."""
    if language != "ar" or not text:
        return text
    found = _arabic(text)
    return text if found is None else found


# ---------- The language of a session ----------


def set_language(language: Language) -> None:
    """Use a language for everything this browser session shows from now on, also when only a part is drawn again."""
    context = get_script_run_ctx()
    if context is None:
        return
    with _lock:
        _sessions[context.session_id] = language
        _sessions.move_to_end(context.session_id)
        while len(_sessions) > _MOST_SESSIONS:
            _sessions.popitem(last=False)


def current_language() -> Language:
    context = get_script_run_ctx()
    return "en" if context is None else _sessions.get(context.session_id, "en")


def t(text: str) -> str:
    """Translate a text for the open session, for the few places that hand it to something other than Streamlit."""
    return translate(text, current_language())


# ---------- The door ----------

_TAG = re.compile(r"(<script\b.*?</script>|<style\b.*?</style>|<[^>]*>)", re.DOTALL | re.IGNORECASE)
_SPOKEN = re.compile(r"\b(aria-label|title|alt|placeholder)=\"([^\"]*)\"")


def translate_html(body: str) -> str:
    """Translate the words between tags and the names for screen readers. Scripts, styles, and all other attributes stay."""
    def spoken(found: re.Match[str]) -> str:
        done = _arabic(unescape(found[2]))
        return found[0] if done is None else f'{found[1]}="{escape(done, quote=True)}"'

    parts = _TAG.split(body)
    for index, part in enumerate(parts):
        if index % 2:
            if not part.lower().startswith(("<script", "<style")):
                parts[index] = _SPOKEN.sub(spoken, part)
        elif part.strip():
            done = _arabic(unescape(part))
            if done is not None:
                parts[index] = escape(done, quote=False)
    return "".join(parts)


def _translate_message(message: Any) -> None:
    for field, value in message.ListFields():
        if field.name in _SKIP:
            continue
        if field.type == field.TYPE_MESSAGE:
            if field.message_type.GetOptions().map_entry:
                continue
            for item in value if field.is_repeated else (value,):
                if field.name == "html" and hasattr(item, "body"):
                    item.body = translate_html(item.body)
                else:
                    _translate_message(item)
        elif field.type == field.TYPE_STRING and field.name in _FIELDS:
            if field.is_repeated:
                value[:] = [_arabic(item) or item for item in value]
            # Markdown may hold tags, above all the style of the whole dashboard, which must stay as it is.
            elif (done := translate_html(value) if _TAG.search(value) else _arabic(value)) is not None:
                setattr(message, field.name, done)
        elif field.name == "columns" and field.type == field.TYPE_STRING and value.startswith("{"):
            setattr(message, field.name, _columns(value))


def _columns(text: str) -> str:
    """Translate the heads of an editable table. Their keys stay."""
    try:
        settings = json.loads(text)
    except ValueError:
        return text
    for column in settings.values():
        for name in ("label", "help"):
            if isinstance(column, dict) and isinstance(column.get(name), str):
                column[name] = _arabic(column[name]) or column[name]
    return json.dumps(settings)


def translate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Translate the heads of a table, and cells that are words of Lumen. Names and numbers of the site stay."""
    if current_language() != "ar":
        return frame
    done = frame.copy()
    for name in done.columns:
        if (done[name].dtype == object or pd.api.types.is_string_dtype(done[name].dtype)) and not _NAMES.search(str(name)):
            done[name] = [(_arabic(cell) or cell) if isinstance(cell, str) else cell for cell in done[name]]
        elif "Location not recorded" in set(done[name].astype(str)):  # The only sentence between names.
            done[name] = done[name].replace("Location not recorded", _arabic("Location not recorded"))
    done.columns = [(_arabic(str(name)) or name) for name in done.columns]
    return done


def _with_options(original: Callable[..., Any]) -> Callable[..., Any]:
    """Translate the choices of a box. The page still gets its own value back, never the translated word."""
    @wraps(original)
    def widget(*args: Any, **kwargs: Any) -> Any:
        if current_language() == "ar":
            shown = kwargs.get("format_func") or str
            kwargs["format_func"] = lambda item: _arabic(str(shown(item))) or str(shown(item))
        return original(*args, **kwargs)

    widget._lumen_translates = True  # type: ignore[attr-defined]
    return widget


def install() -> None:
    """Put the translation into Streamlit once for each process. In English every message passes unchanged."""
    if getattr(ScriptRunContext.enqueue, "_lumen_translates", False):
        return
    original = ScriptRunContext.enqueue

    @wraps(original)
    def enqueue(self: ScriptRunContext, msg: Any) -> None:
        if _sessions.get(self.session_id) == "ar":
            _translate_message(msg)
        original(self, msg)

    enqueue._lumen_translates = True  # type: ignore[attr-defined]
    ScriptRunContext.enqueue = enqueue  # type: ignore[method-assign]
    for name in _OPTION_WIDGETS:
        setattr(DeltaGenerator, name, _with_options(getattr(DeltaGenerator, name)))
        # ``st.selectbox`` was bound to the original when Streamlit was loaded.
        setattr(st, name, getattr(getattr(st, name).__self__, name))


# ---------- Direction ----------

_STYLE = """<style>
.stApp { direction: rtl; }
.stApp :is(p, h1, h2, h3, h4, li, label, td, th, summary, [data-testid="stCaptionContainer"]) { text-align: start; }
.stApp td, .stApp th { unicode-bidi: plaintext; }
/* Pictures, time, code, and numbers do not turn around. */
.stApp :is(video, canvas:not(.kai-page-header__scene), pre, code, kbd, svg, input[type="number"], input[type="range"], [data-lumen-playback], [data-testid="stSlider"],
  [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"], [data-testid="stDataFrame"], [data-testid="stImage"],
  [data-testid="stBidiComponent"], .lumen-camera, #lumen-live-camera) { direction: ltr; }
.lumen-play__bar { direction: rtl; }
/* Streamlit closes the menu to the left; here it stands on the right. */
.stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] { transform: translateX(100%) !important; visibility: hidden; }
/* The bar at the top keeps its order, and the search moves to the free side. */
[data-testid="stHeader"] { direction: ltr; }
.st-key-lumen_palette { right: auto !important; left: 64px; }
[data-testid="stTooltipIcon"] { margin-inline-start: 6px; }
[data-testid="stExpander"] details:not([open]) > summary [data-testid="stIconMaterial"]:first-child { scale: -1 1; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:first-of-type { border-radius: 0 16px 16px 0; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:last-of-type { border-radius: 16px 0 0 16px; }
.stApp, .stApp :is(button, input, textarea, select, h1, h2, h3, h4) { font-family: "Cairo", "Nunito", "Segoe UI", Tahoma, sans-serif; }
</style>"""


def render_direction(font: str | None = None) -> None:
    """Write from right to left while Arabic is chosen, with the font of the reports. ``font`` is its address."""
    arabic = current_language() == "ar"
    if arabic:
        face = f'<style>@font-face {{ font-family: "Cairo"; src: url("{font}") format("truetype"); font-display: swap; }}</style>' if font else ""
        st.html(face + _STYLE)
    # For screen readers, which choose the voice by it.
    st.html(f'<script>document.documentElement.lang = "{"ar" if arabic else "en"}";</script>', unsafe_allow_javascript=True)


__all__ = [
    "Language", "catalog", "current_language", "install", "plural", "render_direction", "set_language", "t", "translate",
    "translate_frame", "translate_html",
]
