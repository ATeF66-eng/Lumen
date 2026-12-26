# Search and filters

**Ctrl+K** (Cmd+K on a Mac), or the Search button at the top right, opens a dialog with pages, cameras, recordings, and
observations. On a phone the button shows only its symbol.

| Key | What it does |
|---|---|
| Arrow down, arrow up | Next or previous result |
| Enter | Opens the first result, or the chosen one |
| Escape | Closes the dialog and gives the focus back |

Words can be English or Arabic: a kind (`helmet`, `خوذة`), a review state, a day (`2026-12-25`, on the clock of the site), or a
part of a camera, zone, recording, or observation number. Every word must fit. At most 80 characters and 6 words are used.

**Events & Review → Find in all recordings** combines words, days, event type, review state, camera, zone, and recording. Each
filter that is set is shown with its own way out, and "Clear all filters" removes them together. The open observation stays open
while filters and pages change; if it does not fit any more, it says "not in this list". The queue of one analysis ("In order of
time") and "Needs review" work as before.

## What it may find

- Pages come from the account's own menu, and each is checked against the role of that moment. Guests and the public demo have no search.
- Cameras, recordings, observations, and their totals come from the repository limited to the account's cameras, before
  anything is compared or counted. There is no separate index.
- Names of workers, notes, file names, and paths are not searched.
- Filters live in the browser session of one account and never in the address. They start empty for another account, or when
  the account's cameras change. Searches are not stored.
- Opening a result checks the account and reads the observation again.

## For other parts of Lumen

```python
st.session_state[FIND_REQUEST_KEY] = Choice(camera="gate", status=ReviewStatus.PENDING)
st.switch_page("app_pages/events_review.py")
```

`Repository` got `EventFilter.words`, `camera_ids()`, `zone_ids(camera)`, and `search_runs(words)`. No table changed. A word
search reads all observations of the account's cameras, because it also looks inside names.

## Going back

Remove the call of `render_palette` in `dashboard/app.py`. For the filters, remove `_FIND` from the options in
`choose_queue`.
