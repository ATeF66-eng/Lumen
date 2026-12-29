# Spatial maps

`lumen.spatial` answers where people stood, moved, and crowded in the picture of one camera, and where events
were. It only reads finished runs. It analyzes nothing again, writes nothing, and has no page of its own.

## Use it

```python
from lumen.schemas import EventType
from lumen.spatial import SpatialMode, SpatialQuery, authorized_spatial_reader

reader = authorized_spatial_reader(
    context, repository, health=authorized_health_reader(context), positions=geometry_log(settings))
query = SpatialQuery(camera_id="cam01", run_ids=("run_1",), event_type=EventType.POSSIBLE_PHONE_USE)

dwell = reader.map(SpatialMode.DWELL, query)
if dwell.available:
    dwell.cells[row][column]   # person-seconds, row 0 is the top
else:
    dwell.reasons              # for example ("camera_moved",)

reader.maps(query)             # all maps after reading the files once
reader.summary(query)          # the numbers without cells, for reports
reader.capabilities("run_1")   # what a run can answer, None if this account has no such run
```

Create the reader for every request from a freshly checked account. It needs `runs:read` and `events:read`. A
run of another camera gives the same answer as a run that does not exist: `run_not_found`. A cache has to
include the camera scope of the account in its key.

## The maps

| Mode | Unit | Meaning |
|---|---|---|
| `dwell` | person-seconds | Observed time of all people in a cell |
| `movement` | track entries | A track counts once per cell it enters after its first one, until it is lost |
| `congestion` | seconds | Time with at least `occupancy_threshold` people. There is no total, because crowded cells overlap in time |
| `confirmed_events` | events | Observations that a person confirmed |
| `unreviewed_events` | events | Observations nobody decided yet. Possible, not established |
| `event_rate` | events per 100 person-hours | Confirmed events of one type against the observed time of people |
| `near_misses` | events | Never available. Lumen has no source that establishes them |

Every result has the numerator, the denominator, the observed intervals, the coverage, and everything that was
left out with its reason and amount. `None` in a cell means not enough observed time, zero means zero.
At most 1,000 intervals are listed; `valid_interval_count` is the real number.

## How it counts

- **Time.** A picture speaks for the time until the next one, if that is at most `gap_cap_s` away (1 second, or
  one and a half steps of a slower run). Longer gaps are missing time. The last picture adds no time.
- **Position.** The foot point of the person box, as in the zone rules, in native pixels.
- **Borders.** A track enters a cell when its foot point is a fifth of a cell beyond the border. Cells crossed
  between two pictures are unknown and not counted.
- **Tracks.** A number belongs to one run and one unbroken stretch. People are never joined between runs.
- **Events.** The time is the start of the observation, the place is the foot point of its stored box. Records of
  the same type, track, place, and start count once. If their reviews contradict each other, none counts.
- **Rates.** They need one event type, at least `min_person_hours` in total and in each cell or zone, and a rule
  that decided in at least 90 % of its opportunities. Rules that watch only some zones or workstations have no
  rate, because the time of people elsewhere is no fair denominator. The 90 % and the default of 1 person-hour are
  chosen, not measured. The share belongs to the whole run, also when only a part of it was asked for.

## When a run is refused

`run_not_completed`, `no_tracks_recorded`, `synthetic_run` (allowed with `include_synthetic`),
`camera_motion_not_measured`, `camera_moved`, `frame_times_unreliable`, `picture_size_mismatch`,
`no_observed_time`, `no_reliable_clock` (use `elapsed_s`).

**Several runs** are combined only if they are live runs with the same settings and picture size, and camera
health watched one unbroken steady view through all of them. When position history is available, it must be readable
and contain no new approval after the first recording starts and before the last recording ends. This includes gaps
between recordings and position changes inside a recording. Otherwise the answer is
`same_view_not_proven_between_runs`. The dashboard starts a new health session with every live run, so today this
is rarely possible. Ask for one run at a time. Time that two runs share counts once. In a single live run, the time
in which camera health doubted the view is left out.

**Zones** are used only when they provably are the ones of the run (`geometry.zones` is `proven`). A run does not keep a copy
of its zones, only a fingerprint of its settings together with them. Zones are looked for on the disk, and then in the
approved [positions of the camera](CAMERA_GEOMETRY.md), if `positions` was given to the reader. So older runs keep their own zones
and values after somebody turned the camera and drew new ones. If no zones have the fingerprint, for example because the old
ones were never approved with a position, runs keep their cells and have no zone values.

`geometry.position` identifies the position approved when the recording began. An approval at the first instant
applies to the entire group. An approval at the exact end belongs to the following recording.

Maps with different `geometry.id` must not be compared cell by cell.

## Cost

A recording of 8 hours with 5 pictures per second and 4 people took about 3 seconds on the development laptop.
Memory does not grow with the length, except for the list of events.

## Remove it

Delete `src/lumen/spatial/`, `tests/test_spatial.py`, and this page. Nothing else uses them, and there is no
migration.
