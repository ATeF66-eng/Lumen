# Needs review

**Needs review** on Events & Review suggests which waiting observations to decide first, because they teach the
models most. The normal queue in order of time stays the default. The list is only a suggestion: it changes no
observation, no decision, and no order in the normal queue. It says nothing about danger, so waiting restricted zone
observations are pointed out above it.

| File | Job |
|---|---|
| `src/lumen/eval/review_priority.py` | Findings, points, mixing, and the random part. Pure functions |
| `src/lumen/eval/review_eligibility.py` | Which reviewed images may be used for training |
| `src/lumen/dashboard/needs_review.py` | The list, and the count of usable images |

## Use it from other code

```python
from lumen.dashboard.needs_review import build_list
from lumen.eval.review_eligibility import export_for_training, read_sides

chosen, looked_at, total = build_list(repository, context)     # only what this account may see
chosen.items[0].event.event_id, chosen.items[0].reasons[0].text, chosen.items[0].random

counted = export_for_training(repository, None, sides=read_sides(split_file))   # counts, writes nothing
counted.images, counted.skipped                                                 # with the reason for each
```

## How it chooses

| Finding | Points | From |
|---|---|---|
| Two compared models differ | 3 | A stored model comparison. Only for people who manage models |
| Often dismissed on this camera | 2 | At least 5 decisions, 40% of them dismissed |
| Close call | 2 | Helmet and no helmet within 15 points, or the lowest quarter of the same score |
| Barely confirmed | 1 | Seen in at most 60% of the pictures |
| New here | 1 | No decision yet for this kind on this camera |
| Light or view changed | 1 | Camera health, up to 10 minutes before |
| Hard to see | 1 | A phone under 24 pixels, or a person under 15% of the picture height |

The points and limits are chosen, not measured. What cannot be checked is listed as "Not known" and gives nothing.

- **One incident, one item.** Records of the same run, camera, kind, and place join if the same track continues within
  30 seconds, or another track within 5 seconds at the same place. If one record was decided, the incident is not
  offered again.
- **Mixed.** Every chosen item lowers others of the same camera, kind, time of day, and condition. At most 4
  of one kind on one camera, and 6 of one recording.
- **One in five by chance**, marked in the list. "How the list was chosen" compares all waiting, suggested, and random
  ones, so what the list favors can be seen.
- **The same data gives the same list.** Workers and names play no part.
- The newest 2,000 observations of each status are looked at.

## Decisions

The page uses its usual form, reasons, and history. The list keeps still while somebody works on it. Every observation
is read again with the rights of the moment. If somebody else decided it meanwhile, that decision stays, the click is
dropped, and the page says so.

## Training images

The labels still follow the review (D-053): a tablet means no phone, a real phone that was not used stays a phone,
and a wrong zone setting or a missed person teaches no model. "Prepare training images", `lumen data
export-reviews`, and the count on this page now also leave out:

- recordings that training keeps aside for its test, other analyses of the same video, and look-alike pictures,
- look-alikes of the fixed test images,
- demonstrations with made-up detections.

The training job divides recordings itself and then asks the same rule (`export_for_training`) what is left, so a download and a
training never disagree. If fewer than three quarters of the needed images are left for training, it does not start and says how
many images show what a test already uses. Practice images that look like a test image are left out too. See
[D-064](../DECISIONS.md#d-064---what-a-test-uses-is-never-learned-from-by-one-rule).

## Remove it

Delete the three files, `tests/test_review_priority.py`, and this page, and undo the small changes in
`events_review.py`, `analytics_reports.py`, `cli.py`, `review_training.py` (`gate`), and `review_learning.py`
(`copies`). Nothing is stored, and there is no migration.
