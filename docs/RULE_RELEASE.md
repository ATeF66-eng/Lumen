# Rule releases

Turns a tried [rule draft](RULE_BUILDER.md) into the rules a camera uses from its next start, and back. Off by default:

```
LUMEN_RULE_RELEASES=true
```

Without it, cameras use the installed configuration exactly as before, whatever was released. Restart Lumen after a change.

## The way

On **Rule Builder**, below the draft and under "Rules in use":

1. **Try** the draft version on a recording ([replay](RULE_REPLAY.md)).
2. **Ask for release.** Needs `rules:draft` and an own draft.
3. **Approve**, with a reason. Needs `rules:publish`. Nothing changes yet.
4. **Release**, with a reason. Needs `rules:publish`. The camera uses it from its next start.
5. **Go back** to an earlier release or to the installed rules, with a reason. That is a new release, not an undo.

`rules:publish` is new and only for administrators. No other role or permission changed. One administrator can do all steps
alone; the history names everybody.

## Checked again at every step

- The draft is still its newest version, and the replay receipt still holds: same draft, rules in use, recording, camera,
  and model files.
- The camera has the approved position and the zones it had when the draft was tried, and it did not move since. The recording
  of the trial shows the present position. See [Camera positions](CAMERA_GEOMETRY.md#rules-belong-to-a-position).
- No other rules were released since. The second of two people always has to try again.
- The replay covers a whole recording of at least 120 seconds, with people in at least 100 pictures, at most 5% lost, made
  with today's models and detection settings.
- The engine can run the rules with the camera's picture size and the model files of now.
- Rules the installation demands (`required_rules`) stay on and are not silenced, for example by waiting more than 60
  seconds. What would not be watched any more is shown before anybody approves.

The limits are constants in `dashboard/rule_releases.py` and `rule_builder/release.py`. They are chosen, not measured.

## What a run does

- Live detection on Windows and Upload & Run ask once, at the start. A running camera keeps its rules through all its
  recordings until somebody starts it again.
- Only the rules, zones, workstations, and machine states come from a release. Models, speed, evidence, messages, and
  recipients stay the installed ones. A release has no place for them.
- If a release cannot be used (another position, other zones, another picture size, a rule that became mandatory, damaged
  files), the installed rules are used. The camera status and "Rules in use" say why and what to do. Monitoring never stops
  because of a release.
- Upload & Run uses a release only with the standard configuration, its own zones, no preset, and the approved picture size,
  and says so. Visitors, the public demo, `lumen run`, `lumen stream`, and the Linux worker never use one.

## Read it from other code

```python
from lumen.dashboard.rule_releases import authorized_rule_releases, release_of_run

releases = authorized_rule_releases(context, repository)        # a freshly checked account, for every action
releases.active("cam01")                                        # Entry or None; .rules is None after "installed rules"
releases.history("cam01")                                       # oldest first: who, when, why, approved by, what came before
release_of_run(run)                                             # {"camera_id", "version", "digest"} or None
```

A recording made with a release has the file `rule_release.json`, named in the `outputs` of its manifest. The manifest format
did not change, so older versions of Lumen can still read these recordings.

## How it is stored

`rule-releases/` in the output folder. Each camera has one numbered file for each release, written once. Each names the
fingerprint of the one before. The newest is active, so there is no pointer that could disagree with the history. A file
gets its name only when it is complete, and only one writer can get a number. After a crash the old release or the new one is
there, never half of one. Proposals and decisions are in `proposals/`, also written once.

Old installations need nothing: no folder means no release. There is no migration, and no YAML file is changed.

Releases and trial results name their scene since 2026-12-27. Older ones stay readable, and their fingerprints stay the same. For
them, the position is the one of the moment of their approval, and any saved zones file of the camera may be the one that was
used. If none has these zones any more, the release has to be made again. The first camera calibration also retires
all releases and trial receipts made before that calibration, including those written by older versions. Lumen uses
the installed rules on the next start until a freshly tested release is published.

An older version of Lumen cannot read releases with a scene. It then uses the installed rules and says that the release cannot be
read. Before going back to such a version, go back to the installed rules on the page, or keep `LUMEN_RULE_RELEASES=false`.

## Turn off or remove

Set `LUMEN_RULE_RELEASES=false` and restart. To remove the code, revert its change. Keep `rule-releases/` if you need the
history; recordings name versions in it.
