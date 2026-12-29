# Camera positions and meters

**Draw Zones → 4. Approve the camera position** says that a picture size, a position, and the saved zones of a camera belong
together. Lumen then notices when one of them changes. An approval starts no detection and changes no rule by itself. Released rules
that were tried with another position or with other zones are not used any more, see below.

## The steps

1. **Camera and picture**: which camera, which size. Dark, blurred, or barred pictures are named. A zone that reaches into black
   bars cannot be approved.
2. **Up is up**, **mounted firmly**, and **the saved zones are where they belong**: somebody confirms each. The confirmation holds
   for exactly this picture and these zones.
3. **Meters**, only if wanted.
4. **What changes** compared with the last approval, then **Approve this position**.

A camera that camera health reports as moved cannot be approved until detection was started again with a new picture. Lumen
never approves anything by itself.

## Meters

A picture holds no meters. Measure at least six points on the same flat floor, for example with a tape along floor marks. Draw a
shape with its corners on them, take its corners, and type the meters. Four points fix the plane. The others are kept out and
check it.

Lumen refuses, with the reason: too few points, points on one line, points too close together, two points at one place, points
that do not fit together (for example mixed-up numbers), and a checking point that is more than 5% of the measured floor or
0.5 m off. These limits are chosen, not measured at your site.

What an accepted plane says is true for feet on that floor, inside the line around the points, while the camera stays as it is.
There is no answer outside, for stairs, or above the floor. It is not a 3D map.

## When a new look is needed

| | |
|---|---|
| The picture has another size | Also with the same shape: nobody knows whether it was cut or scaled, so nothing is converted |
| The camera moved | From camera health, since watching began |
| The zones were changed | Compared with the saved file: shapes, kinds, and which are on. A new name or the same shapes saved again are no change |

## Rules belong to a position

A [rule draft](RULE_BUILDER.md) is tried, approved, and released for one scene: the approved position, or none, and the shapes of
its zones. Both are written into the result of the trial and into the release. They are compared again when somebody asks,
approves, releases, or goes back, and each time a camera starts. If something is different, the installed rules are used, and
the page and the camera status say why and what to do:

- **Approved again**, also with the same picture size and the same zones: try the rules on a recording made since then.
- **Zones changed, deleted, or damaged**: make a draft with the zones of now.
- **The camera moved** after the trial, as camera health saw it, also if it was started again since: approve its position first.
- **The positions cannot be read**: nobody knows whether the rules fit.

The first approval invalidates trial receipts and releases made before any position was approved. Run a fresh trial,
review it, and publish again. A recording that predates the first approval can still be used for a new trial at that
first position. Confirm it shows the same view before using it. Going back to an earlier approved position restores
the identity of that position, so rules tried with it can fit again.

## Going back

"Earlier positions" brings back an older one together with its zones, after showing what changes. It becomes a new entry. If two
people approve at the same time, the second has to look again. An approval that fails changes nothing. As for an approval, a
camera that is reported as moved has to be started again first.

Going back changes two files, the zones and the list of positions, or neither:

- If the zones cannot be written, or the position cannot be added, everything is as before.
- If the position had no zones, the zones file is taken away.
- What the zones file held before is kept as `zones-before-<number>.yaml` beside the positions.
- One change at a time: a second person waits up to 10 seconds and is then told so. A process that ends lets go by itself.
- If the computer stops in the middle, a small file `plan.json` says what was about to happen. The next look at the camera, or its
  next start, finishes or undoes it. Zones that somebody saved in the meantime are not touched. Nothing has to be done by hand.

## What is kept

One small file for each approval in `outputs/geometry/`, never changed later: size, zones, points, errors, who, and when, and the
zones files that were replaced by going back. No picture.

## For other parts of Lumen

```python
geometry_at(settings, camera_id, run.manifest.timestamp_anchor)   # the position of that time, or None
position.floor.meters(x, y)                                       # (3.1, 7.4), or None outside
needs_review(position, resolution=(1920, 1080), zones=zones, zones_known=True)   # "none", "resolution_changed", ...
```

`geometry_at` does not check rights. Check the camera first.

`lumen.camera.scene` compares a position and zones with now, for rules. [Maps](SPATIAL.md) take the zones of an earlier position for
older recordings, so a new approval changes no older map.

To remove the feature, delete the call of `render_camera_geometry` in `app_pages/draw_zones.py`.
