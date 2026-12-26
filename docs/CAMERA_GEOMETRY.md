# Camera positions and meters

**Draw Zones → 4. Approve the camera position** says that a picture size, a position, and the saved zones of a camera belong
together. Lumen then notices when one of them changes. It changes no detection, no rule, no alert, and no chart.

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
| The zones were changed | Compared with the saved file |

## Going back

"Earlier positions" brings back an older one together with its zones, after showing what changes. It becomes a new entry. If two
people approve at the same time, the second has to look again. An approval that fails changes nothing.

## What is kept

One small file for each approval in `outputs/geometry/`, never changed later: size, zones, points, errors, who, and when. No
picture.

## For other parts of Lumen

```python
geometry_at(settings, camera_id, run.manifest.timestamp_anchor)   # the position of that time, or None
position.floor.meters(x, y)                                       # (3.1, 7.4), or None outside
needs_review(position, resolution=(1920, 1080), zones=zones, zones_known=True)   # "none", "resolution_changed", ...
```

`geometry_at` does not check rights. Check the camera first. Maps (B1) and rule drafts (D1) do not read it yet.

To remove the feature, delete the call of `render_camera_geometry` in `app_pages/draw_zones.py`.
