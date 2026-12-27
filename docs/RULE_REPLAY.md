# Rule replay

Tries one saved version of a [rule draft](RULE_BUILDER.md) on a finished recording and compares it with the rules in use.
It is on **Rule Builder** under "Try it on a recording".

It reads the detections the recording stored for every picture. These are exactly what the rules saw, so no model runs.
The engine's own rules and lifecycle run twice, once for each side, and share nothing. A test proves that the replay of
a real run gives the same observations at the same times.

## What it shows

- For each rule: how many observations each side gives, which are the same, at another time, new, or gone, and how long.
- A timeline and a list. "Opens at" is the moment it was certain, which is when a message would be sent.
- A link to stored evidence, only where Lumen really kept an observation of the same person at that time. New
  observations have no pictures.
- What limits the answer: breaks, failed pictures, observations cut by the start or the end, other models, or a recording from
  before the camera got its present position.

**A dash is not zero.** If the recording did not look for `no_helmet`, had no body poses, or kept only boxes above a
higher limit, the rule is "Not known". If the draft changes that rule, there is no result, and the reason is shown.

Fewer observations are not better by themselves. Right and wrong need a recording that a person labelled completely.

## Read it from other code

```python
from lumen.dashboard.rule_replay import authorized_rule_replays

replays = authorized_rule_replays(context, repository)          # a freshly checked account, for every action
receipt = replays.run(draft_id, 2, run_id)                      # or ReplayRejected with .code and a reason
receipt.result.of(EventType.POSSIBLE_MISSING_PPE).removed       # None is unknown, 0 is zero
receipt.result.coverage.complete, receipt.result.limitations
replays.stale(receipt)                                          # () while it still holds
```

Running needs `rules:draft` and `runs:read`, and a recording of the draft's own camera inside the account's scope.
Reading receipts needs `zones:read` and `runs:read`.

A **receipt** is bound to the exact draft version, the rules it was compared with, the recording's stored pictures, the
camera and model files, the position of the camera and its zones, and the way of counting. When one of them changes, `stale` names it. The next recording of the
same camera changes nothing. A receipt approves nothing.

## How it works

- Always from the first picture. A part ends earlier, but never begins later, because a rule needs what came before.
- Both sides use the zones, workstations, and machine states of the draft and the speed and times of the recording. Live
  recordings are judged by time, as they were live.
- Two observations are the same occurrence if they have the same rule, place, and person and overlap. The longest overlap
  wins, then the closest beginning, then the earlier one.
- Pictures out of order, missing ones, or pictures of another recording end it. Nothing is skipped silently.
- It stops when somebody clicks on the page, signs out, loses the right, or when the recording is deleted. Then nothing is
  kept.

The only thing written is one file for each receipt in `rule-replays/` in the output folder. It holds times and counts,
no pictures and no paths.

## Limits

- At most 60,000 pictures, about one hour. Choose an earlier end for longer videos.
- The recording must have the same speed as the draft would use.
- There is no new detection for recordings that lack a signal. Record or upload again instead.
- If detection failed in single pictures, the recording knows how many, but not which.

## Remove it

Delete `src/lumen/rule_builder/replay.py`, `src/lumen/dashboard/rule_replay.py`, `tests/test_rule_replay.py`, this page, and
two lines in `app_pages/rule_builder.py`. The folder `rule-replays/` can be deleted. There is no migration.
