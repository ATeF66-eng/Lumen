# Shadow evaluation

Runs another model beside the one in use on **finished recordings of your site**, and counts where they differ.
Nothing is switched, trained, alerted, or saved besides totals. Nobody labelled these recordings, so a difference does
not say which model is right. For right and wrong, use [model comparison](MODEL_COMPARISON.md).

## Run it

```powershell
lumen shadow-models --model phone --candidate fpi_phone_yolo11s_v5.pt
```

`--model` is `phone`, `ppe`, or `person`. The candidate is a file in the models folder. Without `--run RUN_ID` it takes
the newest three recordings whose video file still exists. It only runs when somebody types it.

| Limit | Option | Default |
|---|---|---|
| Part of each recording | `--start`, `--seconds` | the first 120 s |
| Recordings | `--recordings` | 3 |
| Graphics memory for the models | `--gpu-mb` | 1000 MB |
| Memory of the process | `--memory-mb` | 4000 MB |
| Half of the last 15 pictures faster than | `--frame-ms` | 500 ms |
| Everything | `--timeout` | 1800 s |

## Read it from other code

```python
from lumen.dashboard.shadow_evaluation import authorized_shadow_reader

result = authorized_shadow_reader(context).latest("phone")   # ShadowResult or None
item = result.recordings[0]
item.coverage.complete, item.coverage.frames                 # False: only a part was looked at
item.classes[0].only_candidate                               # boxes that only the candidate gave
item.reasons                                                 # why a recording has no numbers
result.comparison_id                                         # the same two files on labelled images, or None
```

The reader needs `models:manage` and `runs:read`, shows only recordings of cameras the account may see, and refuses the
public demo. The types are in `lumen.eval.shadow`, version `1.0`. A result is one JSON file in `shadow-evaluations/` in
the output folder. It has fingerprints, totals, and the numbers of up to 12 pictures. It has no picture and no path.

## How it works

- **Same pictures.** Each model gets its own complete pass through the normal pipeline, one after the other, with its
  own tracker, rules, and random numbers. The number, time, and content of every picture are noted. If they are not
  equal, nothing is counted.
- **Same settings.** The recording's own settings are used if its fingerprint proves them. Otherwise today's settings
  without zones are used, and the result says `in_use`. Only one model file differs.
- **Nothing stored.** The pipeline runs in its mode for visitors, which writes no run, event, evidence, or picture and
  sends no alert.
- **Its own process.** It has the lowest rank for the processor and a fixed part of the graphics memory. When it ends,
  for any reason, the process is ended too, and with it everything it held.
- **Everything else goes first.** It starts only on a quiet computer, and only if the memory a visitor needs stays free.
  Live detection, a visitor, training, a model comparison, or a video analysis that begins ends it. So do short memory,
  a deleted recording, and an account that lost its rights. An ended evaluation has no result. A model that is too slow
  is different: the part before that is kept and called a part.

## Live detection has no shadow

`lumen.eval.shadow_live.ShadowTap` can hand copies of a few pictures to a second model. It has a short queue, drops
what does not fit, and never makes the caller wait. Tests prove that the pipeline's results are the same with it. It is
**not connected**, because this computer cannot promise the rest:

- Windows gives no program a lower rank on a graphics card, so a second model delays the first one.
- The camera process does not report how long its steps take, so a slowdown would go unnoticed.
- Nobody measured it with a real camera.

## Limits

- Live recordings cannot be used. Live detection keeps only the video with drawings.
- A video analysis is noticed by its growing file, up to about two seconds after its first pictures.
- Both models run in the plain form, not in the faster TensorRT form. Times are for comparing the two only.

## Remove it

Delete `src/lumen/eval/shadow.py`, `src/lumen/eval/shadow_live.py`, `src/lumen/dashboard/shadow_evaluation.py`,
`tests/test_shadow_evaluation.py`, `tests/fixtures/shadow_fake.py`, this page, the `shadow-models` command in `cli.py`,
and `looks_locked` and `hold_shadow_slot` in `inference_resources.py`. The folder `shadow-evaluations/` can be deleted at
any time. There is no migration.
