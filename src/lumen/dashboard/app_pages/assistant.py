"""Assistant page — ask about events, training, and how to use Lumen."""

from __future__ import annotations

import streamlit as st

from lumen.auth.rbac import Permission
from lumen.config import get_settings
from lumen.dashboard.assistant import (
    Answer,
    Assistant,
    AssistantError,
    is_configured,
    service_host,
)
from lumen.dashboard.auth import require_dashboard_access
from lumen.dashboard.components import empty_state, panel, render_page_header
from lumen.dashboard.illustrations import illustration_html
from lumen.dashboard.registry import PAGES, TOOL_PAGES
from lumen.dashboard.runtime import load_repository

PAGE = next(page for page in TOOL_PAGES if page.slug == "assistant")
_ALL_PAGES = {page.slug: page for page in (*PAGES, *TOOL_PAGES)}
_EXAMPLES = (
    "This week's events",
    "What needs review?",
    "How do I train?",
)


def _render_setup() -> None:
    with panel(
        "Connect a free AI service",
        eyebrow="Setup",
        description="The assistant is off until an administrator adds a key.",
        key="assistant_setup_panel",
    ):
        st.markdown(
            "1. Create a free account at [console.groq.com](https://console.groq.com/keys) and create "
            "an API key.\n"
            "2. Open the file `.env` in the Lumen folder and add the line below with your key.\n"
            "3. Close the Lumen window and start Lumen again."
        )
        st.code("LUMEN_ASSISTANT_API_KEY=your-key", language="bash")
        st.caption(
            "Keep the key private and never share the .env file. Questions and event details such as "
            "type, time, and camera are sent to the service. Pictures, video, and names are not."
        )


def _render_pages(slugs: list[str], position: int) -> None:
    for slug in slugs:
        page = _ALL_PAGES[slug]
        if st.button(f"Open {page.title}", icon=page.icon, key=f"assistant_open_{position}_{slug}"):
            st.switch_page(f"app_pages/{page.module_name}.py")


def render() -> None:
    """Render the chat, or how to set it up."""
    auth = require_dashboard_access(Permission.ASSISTANT_USE, allow_public_demo=True)
    settings = get_settings()
    render_page_header(PAGE.title, PAGE.purpose, eyebrow=PAGE.group, show_logo=True, scene="bubbles")
    if settings.is_public_demo:
        empty_state("Not available in the public demo", "The assistant needs your own Lumen.")
        return
    if not settings.external_transfer_allowed:
        st.info("Assistant transfers are disabled pending owner approval.")
        return
    if not is_configured(settings):
        _render_setup()
        return
    repository = load_repository()
    # Each account has its own chat, also when two people use the same browser.
    chat: list[dict] = st.session_state.setdefault(f"assistant_chat_{auth.user_id}", [])
    notice, clear = st.columns([4, 1], vertical_alignment="center")
    notice.caption(
        f"Questions and event details are sent to {service_host(settings)}. Pictures, video, and "
        "registered names are not. Answers can be wrong, so check the event itself."
    )
    if clear.button("Clear chat", key="assistant_clear", disabled=not chat, width="stretch"):
        chat.clear()
        st.rerun()

    for position, item in enumerate(chat):
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            _render_pages(item.get("pages", []), position)

    question = None
    robot = st.empty()
    if chat:
        robot.html(illustration_html("assistant", state="answered", small=True, play=str(len(chat))))
    else:
        robot.html(illustration_html("assistant"))
        for column, example in zip(st.columns(len(_EXAMPLES)), _EXAMPLES, strict=True):
            if column.button(example, key=f"assistant_example_{example}", width="stretch"):
                question = example
    question = st.chat_input("Ask about Lumen", max_chars=1000, key="assistant_input") or question
    if not question:
        return
    robot.empty()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        thinking = st.empty()
        thinking.html(illustration_html("assistant", state="thinking", small=True))
        try:
            with st.spinner("Looking it up"):
                answer: Answer = Assistant(settings, repository, auth).ask(question, chat)
        except AssistantError as exc:
            thinking.empty()
            st.error(str(exc))
            return
    chat.append({"role": "user", "content": question})
    chat.append({"role": "assistant", "content": answer.text, "pages": answer.pages})
    st.rerun()


if __name__ == "__main__":
    render()
