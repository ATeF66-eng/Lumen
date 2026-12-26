# Model drift

Answers one question for each camera and model: does it still behave as in a period that somebody chose as good? The
panel "Is it still working as before?" is on **Analytics & Reports**. It never trains, switches, or silences anything,
and it sends nothing.

## Three different things

| | Measured by | What it can say |
|---|---|---|
| **Pictures and coverage** | light and sharpness from [camera health](CAMERA_HEALTH.md), size of people, missing pictures, a moved camera | The input changed. Look at the camera first. |
| **Predictions** | confidence, share of missing helmets and vests, phones for each person | Lumen predicts differently. The work may have changed. It does not say that the model is better or worse. |
| **Quality** | recordings that a person labelled completely, chosen by chance, in both periods | Lumen finds less, or raises more false alarms. |

If the camera changed, the advice is always "Check camera or coverage", also when predictions changed with it. What
reviewers decided is shown beside this and never leads to a warning, because they see only what Lumen reported.

## Use it

1. Choose the camera and the model, and open **Choose a reference period**. It needs `models:manage`, at least 6
   recordings with equal settings and a known time, and 1 hour together.
2. There is one check a day, at 00:00 UTC, over the last 7 days. The checks are worked out again from the stored
   recordings when somebody looks, so there is no schedule, and looking twice changes nothing.
3. A changed model, picture size, speed, or detection limit makes recordings incomparable. They are left out and
   counted, and the panel asks for a new reference. Pinning one is always a decision of a person. Old ones are kept.

To measure quality, label whole recordings that were chosen **by chance**, some of the reference period and some later:

```powershell
lumen label-recording --run RUN_ID --model phone --event-labels labels.json --labelled 0-1200 --by-chance
```

The label file is the one of `compare-models`. Only the counts are kept.

## Read it from other code

```python
from lumen.dashboard.model_drift import authorized_drift_reader

reader = authorized_drift_reader(context, repository)      # runs:read and events:read, only cameras of the account
for item in reader.summary("cam01"):                       # models without a reference are not listed
    print(item.task, item.finding, item.open_warnings)     # camera, quality, predictions, steady, not_enough, ...
report = reader.report("cam01", "phone")
report.latest.changes[0].recent                            # None is unknown, 0 is zero
```

## Warnings

The limits are in [`configs/monitoring/model_drift.yaml`](../configs/monitoring/model_drift.yaml), with a version that every result names. They
are starting values, not values proven for your site.

- A change counts when it is larger than the limit **and** chance hardly explains it. Whole recordings (or watched
  hours) are drawn again 500 times for that, because pictures of one recording are much alike.
- Only equal times of the day are compared, in parts of 6 hours, with the weights of the reference.
- A warning begins after 3 checks in a row, ends after 3 without the change, and does not come back within 7 days.
  A check that cannot say anything counts for neither side.
- Light, sharpness, and missing pictures are also checked for the last day alone, for changes that come suddenly.

## Where the numbers come from

Up to 24 recordings a day, and 60 pictures spread over each. References and labels are JSON files in `model-drift/` in
the output folder, with numbers, a name, and a time. There are no pictures, tracks, or workers. Nothing else is stored.

## Limits

- Uploaded videos without a known recording time are not used.
- Light and sharpness exist only for cameras that were watched while they ran, for 30 days.
- Settings are compared by the copy each recording keeps. If only its zones may be different, predictions are compared,
  but quality is not.
- Test images (C1) do not belong to a camera or a day, so model comparisons and shadow evaluations are only linked.
- An account limited to some cameras has no Analytics page in its menu. The reader works for it.

## Remove it

Delete `src/lumen/eval/drift.py`, `src/lumen/eval/drift_runs.py`, `src/lumen/dashboard/model_drift.py`,
`configs/monitoring/model_drift.yaml`, `tests/test_model_drift.py`, this page, two lines in `analytics_reports.py`, and the
`label-recording` command in `cli.py`. The folder `model-drift/` holds the references; delete it when they are no longer
needed. There is no migration.
