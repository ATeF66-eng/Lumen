# Spatial map view

**Where it happens** on Analytics & Reports shows the maps of [`lumen.spatial`](SPATIAL.md). The numbers come from
there; this part only chooses, draws, compares, and exports.

| File | Job |
|---|---|
| `src/lumen/dashboard/spatial_map.py` | The panel, its filters, the comparison, rights, and downloads |
| `src/lumen/dashboard/spatial_render.py` | HTML, CSV, and PNG. Pure functions |
| `src/lumen/dashboard/app_pages/analytics_reports.py` | One import and one line: `render_spatial_panel()` |

## Use it from other code

```python
from lumen.dashboard.spatial_map import Period, Selection, SpatialSource, build_views, export
from lumen.spatial import SpatialMode

chosen = Selection("cam01", SpatialMode.DWELL, None, 32, 2, Period("run_1", 0, 600))
views = build_views(SpatialSource(context, repository), chosen)   # ValueError carries the reason in words
views[0].result.total, views[0].unit

export("csv", chosen, repository, context, session_token)          # checks the session and reads the data again
```

`SpatialReader.zone_shapes(run_id)` returns the outlines of proven zones. It was added for this view.

## Rules

- **Layers** without support are not in the list. "Not available here" gives the reason for each. A rule that did
  not run is unavailable, not zero. Near misses are always unavailable.
- **Filters**: camera, day, recording, part of the recording, kind of observation, zone, and cells across (16 to
  64). There is no shift filter, because Lumen has no definition of shifts. The zone filter keeps its cells strong
  and shows the value of the zone.
- **Drawing**: the area has the shape of the picture, one cell is one rectangle, and nothing is smoothed. The
  background is plain. Camera pictures are not offered. Zero is empty, unknown is gray and hatched.
- **Comparison**: two parts of one recording that do not overlap, or two live recordings whose view was proven to
  be the same. Both maps share one scale. Values are divided by the observed time of each period; the totals beside
  them are not. Rates stay as they are.
- **Rights**: every rerun and every download checks the account again, and a file is built from the data at the
  moment of the click. A reviewer finds only the granted cameras.
- **Cache**: at most 6 results in the browser session. The key holds the account, the role, its cameras, the
  question, and a fingerprint of the run, its positions, zones, and reviews. Live recordings are not cached,
  because camera health may still change.
- **Files** hold totals, zone names, and the period. They name no camera, recording, person, or path. The PNG
  numbers the zones; names in other scripts than Latin are only in the CSV.
- **Public demo**: only its made-up recordings, marked as illustrative.

## Remove it

Delete the import and the line in `analytics_reports.py`, the two modules, `tests/test_dashboard_spatial_map.py`,
and this page. There is no migration and no stored data.
