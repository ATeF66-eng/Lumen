# Simulated scenarios

**Demo Mode → Scenarios** has five small situations: a possible missing helmet, a phone or a tool, a camera that was turned, two
drafts of a rule, and where people spend time. Each has a goal, two or three steps, a time slider, what to expect, and why.

Everything is made up and says **SIMULATED**, also inside the picture. There is no recording, no model, no database, and no file.
The made-up signals go through the real rules (`PhoneUseRule`, `MissingPpeRule`), the real view check (`view_offset`), and the
real map (`SpatialAccumulator`). So the numbers are calculated and not written down, but they say nothing about accuracy.

- "Start again" goes back to second 0, and "Leave the scenario" closes it. Opening another page forgets everything.
- If a part of Lumen is missing, only its scenario is switched off, with the reason.
- The page needs the same right as the other demo pages (`runs:read`) and is also in the public demo. No role changed.

To add one, write a function that returns a `Result` and an entry in `SCENARIOS` (`src/lumen/demo/guided.py`). The first use
of all five takes about a second, and later ones nothing.

To remove the page, delete its entry in `DEMO_PAGES`.
