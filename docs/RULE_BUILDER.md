# Rule Builder

Writes **drafts** of the safety-rule settings of one camera and says what the present engine would really do with them.
A draft is not read by live detection, by recordings, or by alerts.

## Use it

**Rule Builder** is in the menu of engineers and administrators.

1. **New draft:** choose the camera, the configuration to start from, and its zones and workstations.
2. **Change it:** each rule has its own fields. Everything else is kept from the configuration and shown as kept, such as
   the rule that a missing helmet must be clearly seen. Saving makes the next version; older versions stay.
3. **Check this version:** *Ready*, *Nothing to watch*, or *Not possible*, with a reason and what to do.

Example: camera `cam01`, zones with only "Welding Area", *Possible missing helmet or vest* with Helmet, seen for 5
seconds, a pause of 60 seconds, only inside zones.

## What the engine can and cannot do

| Wish | Answer |
|---|---|
| Two sets of settings for one rule | Not possible. A camera has one set for each rule. |
| One zone of several, for helmets, entries, or workstations | Not possible. A rule watches every zone that fits. Use a zones file with only that zone. |
| Zones for phones | Not possible. The whole picture is watched. |
| Only while a machine runs | Only for possible inactivity, and only with machine states newer than 15 minutes. |
| How urgent it is, who gets a message | Not part of a rule. Messages are set on **Alerts**. |

*Seconds* and *pictures in a row* are different fields. The check shows the speed of the camera, so pictures can be read
as time. Videos that are slower than `final_config.yaml` get scaled numbers of pictures, as in a real run.

## Who may do what

- New permission `rules:draft`, for engineers and administrators. It opens the page and allows creating, changing,
  copying, and discarding **own** drafts. No existing permission or role lost or gained anything else.
- `zones:read` is enough to read drafts from code, never to change them. Reviewers, Guests, and the public demo have
  no access. Drafts of cameras outside an account's scope look as if they did not exist.

## Read it from other code

```python
from lumen.dashboard.rule_drafts import authorized_rule_drafts

drafts = authorized_rule_drafts(context, repository)            # a freshly checked account, for every action
revision, summary = drafts.check(draft_id, 2)                   # exactly version 2
revision.digest                                                 # changes with any part of the draft
revision.content.loaded()                                       # LoadedConfig, as the pipeline takes it
summary.state, summary.facts_digest                             # ready, missing, or blocked; what it was judged on
summary.of(EventType.POSSIBLE_MISSING_PPE).problems
```

`Revision` and `CapabilitySummary` cannot be changed. A revision holds a copy of its zones, workstations, and machine
states. `drafts.prepared(revision.content, summary.camera)` applies the scaling for slow videos.

## How it works

- `lumen.rule_builder.draft`: the draft. It is a complete configuration, not a list of changes. Limits come from the
  configuration classes, so they are written down once.
- `lumen.rule_builder.check`: asks the engine's own preflight and rule factory. It adds only what they do not check:
  model files, wishes, and old machine states.
- `lumen.rule_builder.store`: one file for each version in `rule-drafts/` in the output folder, written once. Two people
  cannot save the same version, and a file changed by hand is refused.

## Limits

- The size and speed of the pictures come from the newest finished recording of the camera. Without one, the answer is
  "missing", not "ready".
- Classes are read from the model files. A file that cannot say them counts with the classes of the configuration.
- The engine never lets a machine state expire. The check says so when the newest one is old.

## Remove it

Delete `src/lumen/rule_builder/`, `src/lumen/dashboard/rule_drafts.py`, `src/lumen/dashboard/app_pages/rule_builder.py`,
`tests/test_rule_builder.py`, this page, the page entry and its line in `registry.py`, and `RULES_DRAFT` in `rbac.py`. The
folder `rule-drafts/` can be deleted. There is no migration.
