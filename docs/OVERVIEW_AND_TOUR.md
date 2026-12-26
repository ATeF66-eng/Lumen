# Own overview and tour

## Arrange the overview

**Overview → Arrange this page** orders and hides cards: Review numbers, Needs attention, Recent analyses, and, hidden until
chosen, Cameras now, Your scheduled reports, and Shortcuts. Every change is shown as a preview at once. "Save" keeps it for the
account, "Cancel" drops it, and "Restore the usual order" goes back.

- The card that says what waits for a decision always stays on top and cannot be hidden.
- All controls are ordinary buttons and boxes, so they work with a keyboard and on a phone. Nothing has to be dragged.
- Cards change their place, never their numbers.
- The rights of a card are checked each time it is drawn. A card the role may not see any more is gone, also if it was saved.

## The tour

New accounts are offered a short tour in the sidebar. It explains where observations are, how to look at evidence, and what a
dash means, and draws a still frame around the control it speaks of. "Later" goes on from the same step another time, "Skip the
tour" ends it, and "Take the tour" starts it again.

It only has steps about pages the account can open, and it never starts a camera, an upload, or a training. On Try Lumen it
stays hidden, so nobody leaves that page and stops their own camera by accident. Visitors and the public demo have no tour.

## What is kept

One small file for each account, `outputs/preferences/<hash>.json`: names of cards, whether they are shown, and the step of the
tour. No data of the site. A damaged file, or one of a newer Lumen, counts as empty. Delete the folder to reset everybody.

## For other parts of Lumen

```python
preferences.load(context).overview               # or None
preferences.save(context, {"tour_done": True})   # changes one thing and keeps the rest
```

A new card needs an entry in `CARDS` and a function that draws it. It appears last for people with an own order.

## Going back

Remove the calls of `render_tour` and `render_tour_start` in `dashboard/app.py`. In `app_pages/overview.py`, call `numbers()`,
`attention()`, and `recent()` instead of `render_cards`.
