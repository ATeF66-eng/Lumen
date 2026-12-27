# English and Arabic

Everybody chooses **English** or **العربية** at the bottom of the sidebar. It is saved for the account, so two people on one
browser each get their own. Visitors have the choice at the top of Try Lumen. Before signing in, the page is English.

## How it works

Pages write English. Just before a message goes to the browser, its words are looked up in one catalog
(`src/lumen/dashboard/i18n/ar.json`). So no page knows about languages, and what is stored, compared, sent, or logged stays
English: review states, kinds of events, names of cameras, zones, models, and people.

- The key of a text is the English text. `{}` stands for a part that is only known while running. If the order differs in Arabic,
  write `{0}`, `{1}`.
- A text without Arabic stays English. Nothing fails.
- A list holds the forms for one, two, 3 to 10, and all other numbers: `["ملاحظة واحدة", "ملاحظتان", "{0} ملاحظات", "{0} ملاحظة"]`.
- Kinds, review states, and measures come from the words of the reports (`lumen.reporting.words`), so both say the same. A
  report still has its own language, which begins with the one of the page.
- Times, paths, model names, and numbers keep their order from left to right inside Arabic sentences.

## Names are never translated

A camera called "Open" stays "Open", and so do zones, people, files, drafts, and everything people write. A text cannot say whether it
is a word of Lumen or a name, so nothing is guessed. Names are the rule, and words are declared:

| Where | What happens without a declaration | How a word is declared |
|---|---|---|
| A part of a sentence, `{}` | Shown as it is | `i18n/parts.json` lists the places of parts that are texts of Lumen |
| A choice of a box | Shown as it is | `format_func=t`, or `format_func=words_of(LABELS)` |
| A cell of a table | Shown as it is | The column is in `WORD_COLUMNS` |
| `st.text` | Shown as it is | Not possible. Use it for notes and reasons of people |
| A text that is only a name, or a name between " · " | **Translated if it is a known text** | Give the name through `own(name)` |

`tests/test_i18n_names.py` builds two sites that differ only in their names. In one of them all names are words of Lumen. Every page
has to look the same in both.

Arabic is written from right to left, in the font of the reports (Cairo). Video, pictures, drawings, sliders, charts, code, and
number boxes keep their direction, so time and coordinates never turn around.

## Adding a text

Write it in English in the page and add it to `ar.json`. If a name of the site stands alone in it, use `own`. A test
reads the code and fails with file and line if a text has no Arabic. It finds the texts in calls that show something, the headings
and fixed words of tables, and the phrases a module keeps in a list of its own, such as what camera health found.

## What stays English

- Before signing in, and the public demo.
- Texts inside the drawing canvas of Draw Zones, inside Streamlit's own menu, calendar, upload box, and tables' tools.
  Streamlit or the browser writes them.
- The messages of the visitor's camera ("Start my camera", "Your turn", ...) and the notice for a lost connection.
- Reasons that Lumen stored in English, answers of the assistant, explanations of rules in "Technical details", and errors of other
  programs.
- Codes that are the same everywhere: roles (`operator`), permissions (`runs:read`), names of files, cameras, and stations.
- Telegram messages have their own setting on **Alerts**.

## Going back

Remove `install()` in `dashboard/app.py`. Everything is English then, and nothing else changes.
