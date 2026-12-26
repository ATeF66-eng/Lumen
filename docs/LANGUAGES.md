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
- In tables, heads and words of Lumen are translated. Columns with names or numbers of the site are left as they are.

Arabic is written from right to left, in the font of the reports (Cairo). Video, pictures, drawings, sliders, charts, code, and
number boxes keep their direction, so time and coordinates never turn around.

## Adding a text

Write it in English in the page and add it to `ar.json`. A test reads the code, finds every text people see, and fails with file
and line if one has no Arabic.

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
