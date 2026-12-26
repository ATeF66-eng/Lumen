# Model comparison

Compares the model in use with another one on exactly the same images, and says what is not known. It never
trains, switches, or changes a model. The rule for accepting a trained model is still the one in
[D-054](../DECISIONS.md#d-054---models-train-from-reviews-in-the-dashboard).

## Run it

```powershell
lumen compare-models --model phone --candidate fpi_phone_yolo11s_v5.pt
```

`--model` is `phone`, `ppe`, or `person`. The candidate is a file in the models folder. Without it, only the current
model is measured. Live detection must be off, because both need the graphics card. The result appears on
**Train Models** under "Compare models". It is a file in `model-comparisons/` in the output folder.

For whole observations, analyze one labelled recording with each model and add:

```powershell
lumen compare-models --model phone --candidate NEW.pt --event-labels labels.json --current-run RUN_A --candidate-run RUN_B --labelled 0-3600
```

## Read it from other code

```python
from lumen.dashboard.model_comparison import authorized_comparison_reader

result = authorized_comparison_reader(context).latest("phone")     # ModelComparison or None
general = result.set_named("general")
general.candidate[0].recall                                        # None is unknown, 0 is zero
general.changes[0].verdict                                         # better, worse, no_clear_difference
result.decision.better, result.decision.reason                     # better is None if the rule was not applied
```

The reader needs `models:manage` and refuses the public demo. The types are in `lumen.eval.comparison`, version `1.0`.
A result has fingerprints of the models, images, labels, settings, and program versions. It has no image, and no path.

## How it counts

- **Test images.** The fixed test images of `scripts/prepare_review_base.py`, and the reviews of recordings that
  training keeps aside. Every test image is compared with the training images first. Identical images, nearly
  identical ones, and images of a recording that is also on the training side are left out and counted.
- **Boxes** are right from 50% overlap with the same class, as in training. An image without a label file is
  unknown. An empty label file is a known zero. A helmet review says nothing about the vest.
- **The likely range** of a difference draws the scenes again 1,000 times. Similar images and people cut from one
  photo are one scene. "Better" and "Worse" need a range that does not include 0.
- **The decision** comes from the training job of that file. If there is none, the same rule is applied to all
  labelled images. Without held-out reviews there is no decision.
- **Whole observations** are matched by time and place (D-034), only inside the time that was labelled completely.
  False alarms per hour need at least half an hour of it.
- **Speed** is measured one image at a time after a warm-up, in the order current, new, new, current. If one model
  differs from itself by more than 15%, no speed is shown. It is the plain model file, not the faster live form.
- **Confirmed reviews** divided by decided ones is not recall: nobody reviews what a model missed.

## Limits

- Which images trained the models before Lumen had this check is not recorded. Only the practice images and the
  reviews can be compared.
- Training jobs from before this page kept totals only.
- The test images do not come from your site. Held-out reviews and event labels do.

## Remove it

Delete `src/lumen/eval/comparison.py`, `src/lumen/eval/comparison_run.py`, `src/lumen/dashboard/model_comparison.py`,
`tests/test_model_comparison.py`, this page, the `compare-models` command in `cli.py`, and two lines in
`train_models.py`. The folder `model-comparisons/` can be deleted at any time. There is no migration.
