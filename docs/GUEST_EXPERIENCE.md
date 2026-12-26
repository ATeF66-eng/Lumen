# Try Lumen: the visitor experience

Lumen has two separate faces:

| | Try Lumen | The site dashboard |
|---|---|---|
| For | friends, visitors, possible customers | the people who run and review the site |
| Account | Guest | Viewer, Reviewer, Operator, Engineer, Admin |
| Camera | the visitor's own phone or computer | the site's cameras |
| Shows | live detection on that camera | recordings, events, evidence, reports, settings |
| Stores | nothing | runs, events, and evidence |

A Guest account opens only the Try Lumen page. The site's pages are not registered for it, the pages and
the repository refuse it, and every API and media route answers 403. Viewers, Operators, Engineers, and
Admins can open Try Lumen too, from the sidebar.

## Let somebody try Lumen

1. Start Lumen with accounts turned on and `LUMEN_DASHBOARD_USB_CAMERA=true` (Start Lumen does both).
2. As Admin, open **Settings & Access**, then **User & role administration**. Create a user with the role
   `guest`. On the command line: `lumen auth create-user --role guest`.
3. Make one account per person. Two people with the same account share one place, and one takes it from
   the other.
4. Send the https address and the account details separately. Browsers give a page the camera only over
   https, or on the computer that runs Lumen.
5. Disable the account when the person is done. Running detection ends within 10 seconds.

Existing Viewer accounts stay Viewers and can still read recordings and events. Change the role by hand for
people who should only try Lumen.

## Turn it off, pause it, or change it

**Settings & Access → Visitor detection** is for Admins. It shows how many people use detection or wait,
measurements, and the last problem. It never shows pictures, detections, or names.

- **Pause** lets running turns finish and starts no new ones, until you continue or restart Lumen.
- **Visitors can use detection** turns it off at once and is remembered. Running turns end.
- `LUMEN_GUEST_CAMERAS=0` removes it completely. This and the number of visitors at the same time need a
  restart. Everything else on the page applies at once and is kept in `outputs/guests/settings.json`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LUMEN_GUEST_CAMERAS` | `1` | visitors at the same time, 0 to 4 |
| `LUMEN_GUEST_SESSION_SECONDS` | `600` | length of a turn * |
| `LUMEN_GUEST_IDLE_SECONDS` | `15` | a turn ends after this long without pictures |
| `LUMEN_GUEST_QUEUE_ENABLED` | `true` | let people wait * |
| `LUMEN_GUEST_QUEUE_MAX_SIZE` | `20` | longest line * |
| `LUMEN_GUEST_QUEUE_HEARTBEAT_SECONDS` | `10` | how often a waiting browser asks |
| `LUMEN_GUEST_QUEUE_TIMEOUT_SECONDS` | `45` | a silent browser loses its place |
| `LUMEN_GUEST_RESERVATION_SECONDS` | `30` | time to start when it is your turn * |
| `LUMEN_GUEST_COOLDOWN_SECONDS` | `60` | pause between two turns of one account * |
| `LUMEN_GUEST_MAX_REQUESTS` | `3` | pictures under way per visitor |
| `LUMEN_GUEST_MAX_FPS` | `20` | pictures accepted per second and visitor |
| `LUMEN_GUEST_MAX_PICTURE_BYTES` | `400000` | largest picture |
| `LUMEN_GUEST_MAX_SIDE`, `LUMEN_GUEST_MAX_PIXELS` | `1920`, `2073600` | largest picture size |
| `LUMEN_GUEST_STARTS_PER_MINUTE` | `5` | starts per account |
| `LUMEN_GUEST_DEFAULT_QUALITY` | `auto` | `auto`, `low`, `medium`, `high` * |
| `LUMEN_GUEST_DURING_LIVE` | `false` | let visitors in while the site camera runs * |
| `LUMEN_GUEST_INFERENCE_MODE` | `isolated` | `isolated` or `shared` * |
| `LUMEN_GUEST_SHARED_IDLE_SECONDS` | `120` | unload shared models after this long without visitors |
| `LUMEN_GUEST_MIN_FREE_MEMORY_MB` | `4500` | do not start with less free memory; 0 skips the check |
| `LUMEN_GUEST_MIN_FREE_GPU_MB` | `1000` | the same for the graphics card |

\* An Admin can also change these in Settings & Access. That choice then wins over the variable.

## Turns and the line

- First come, first served, one place per account. The camera stays off while someone waits.
- When a place is free, the first person gets 30 seconds to start. Otherwise the next one is asked.
- A turn has one fixed end, decided by the server. Stopping, switching cameras, a second tab, or a lost
  connection never moves it. Who comes straight back continues the old turn.
- After a full turn, the same account waits 60 seconds, so that others get in first.
- "Estimated wait" is the longest case: everybody ahead uses the whole turn.
- A phone browser may put a page in the background to sleep. A waiting visitor should keep the page open.

## Who may use the graphics card

1. The site camera, 2. training, 3. visitors.

Visitors never delay the others. When the site camera or a training starts, running turns end within about
a second and people in the line keep their place. Training loads nothing until every visitor process is
gone, also when it was started with `lumen train-from-reviews`. If one does not leave within 25 seconds,
training stops with a message instead of running out of memory. All programs must use the same
`LUMEN_OUTPUT_DIR`, because the locks are in `<output>/locks`.

Two limits: Lumen does not notice other programs that use the graphics card, apart from the memory check.
Analyses on Upload & Run are not counted either, so pause visitors during a long one.

**Supported setup: one dashboard process per computer.** The line and the time limits live in that process
and start fresh with it. A second process has its own line, but the locks still keep the total number of
visitors at `LUMEN_GUEST_CAMERAS`.

## Picture quality

| | Size | Pictures per second | JPEG |
|---|---|---|---|
| Low | 640×360 | 8 | 55 |
| Medium | 960×540 | 12 | 70 |
| High | 1280×720 | 15 | 78 |

Upright phones send the same sizes upright. The shape is kept, nothing is cut, and small camera pictures are
never enlarged. The returned picture has the same size and JPEG quality.

**Automatic** starts at medium, or at low on slow mobile networks and with data saving on. It steps down
after four bad seconds: a delay above 450 ms, failed requests, or barely half of the wanted results. It steps
up after 12 good seconds. If a step up fails, the next try waits twice as long. Changing the size starts
tracking again, so person numbers can change.

The numbers on the page are measured: "Detection speed" is what the AI finished, "Delay" is the time from
taking a picture to its result, and the line below shows what was sent and shown.

## What is sent, kept, and never saved

- **Sent:** small JPEG pictures to the computer that runs Lumen, and the pictures with boxes back to the
  same browser. With an https address both are encrypted on the way. With a tunnel service, that service
  handles the connection and could technically see it.
- **Kept in memory:** the newest picture and result, and the last five detections. They are gone when the
  turn ends.
- **Never saved:** pictures, video, detections, events, evidence, or training pictures. The pipeline runs in a
  mode that refuses to start if anything would store or send data. No worker tags are read, no alerts are
  sent, and there is no face recognition or sound.
- **Kept after a turn:** counts and speeds of the last 50 turns, without a name, until Lumen restarts. The
  security log keeps sign-ins and Admin actions, as for every account.

"Never saved" describes what Lumen does. Windows can move parts of any program's memory to its page file, and a
visitor can take a screenshot.

The camera goes off when somebody presses Stop, leaves or hides the page, or locks the phone. Only a click
turns it on again.

## Separate or shared models

`isolated` (default) starts one process with its own models for every turn. `shared` keeps one process with
one set of models. Each visitor still has own pictures, tracking, and events, and the model calls take turns.

Shared saves memory with more than one visitor, and a new visitor starts faster while the models are still
loaded. The price is weaker separation: the pictures of all visitors are opened in the same process, so a
crash or a flaw in the picture library would touch all of them. That is why it is off by default. If shared
detection fails twice in a row, Lumen uses separate processes until someone saves the settings again.

To go back, choose **Separate models** in Settings & Access or set `LUMEN_GUEST_INFERENCE_MODE=isolated`.

## Measurements

Measured on 2026-12-26 with an RTX 3050 6 GB laptop, 16 GB of memory, TensorRT, and a warehouse clip of
1280×720. No browser or network was involved. "Delay" is from handing over a picture to its result.

| Case | Visitors | Results/s each | Delay, median / 95% | Memory | Graphics memory | First result |
|---|---|---|---|---|---|---|
| Before (D-058), 960×540 at 15/s | 1 | 14.9 | 52 / 67 ms | 3.5 GB | 393 MB | 11.8 s, cold |
| Separate, low | 1 | 8.0 | 47 / 62 ms | 3.5 GB | 393 MB | 5.4 s |
| Separate, medium | 1 | 12.0 | 47 / 63 ms | 3.5 GB | 393 MB | 5.5 s |
| Separate, high | 1 | 15.0 | 47 / 78 ms | 3.5 GB | 393 MB | 5.4 s |
| Shared, medium | 1 | 12.0 | 47 / 63 ms | 3.5 GB | 393 MB | 5.3 s |
| Shared, medium | 2 | 12.0 | 47–62 / 78 ms | 3.6 GB | 393 MB | 7.4 s |
| Shared, medium | 3 | 11.9–12.0 | 47–62 / 62–78 ms | 3.6 GB | 393 MB | 7.3 s |

In the shared runs with two and three visitors, all 1,173 results carried the right visitor's mark. The first
row was the first start of the day, so its 11.8 s is not a fair comparison. The delays are too close together
to claim that the new version is faster. What changed is that high quality now works at 1280×720, and that low
quality needs less than half the traffic of medium: 13 KB per picture sent and 19 KB back, instead of 29 and 40.

Not measured: a real phone, a tunnel or mobile network, four visitors, and several hours without a break.

Repeat it with Lumen closed:

```powershell
python scripts/bench_guest_camera.py --clip <video without private content> --quality medium
python scripts/bench_guest_camera.py --clip <video> --mode shared --visitors 2
```

Compare automatic quality on a real connection with the numbers on the Try Lumen page.

## Problems

| Message or problem | What to do |
|---|---|
| "The browser hides the camera here" | Open the https address. A plain http address works only on the computer that runs Lumen. |
| "The camera is blocked" | Allow the camera with the icon next to the address. On an iPhone: Settings → Apps → Safari → Camera. If Windows blocks it: Settings → Privacy & security → Camera. |
| "Another program is using the camera" | Close video calls and other tabs that use it. |
| The camera does not open inside a chat app | Open the link in Chrome or Safari. Browsers inside other apps often block cameras. |
| Full screen looks different on an iPhone | iPhones allow real full screen only for videos, so the page fills the window instead. |
| "You are using detection somewhere else" | Press **Use it here**, or close the other tab. |
| The page does not move on while waiting | Keep it open and the screen on. |
| "The computer is busy at the moment" | An Admin sees the missing memory under Visitor detection. Close other programs. |
| "Detection stopped by itself" | An Admin sees the reason under **Measurements**. `models`: a model file is missing. `gpu` or `memory`: the graphics card or the memory. `busy`: another Lumen process runs visitors. |

## Go back to an older version

No database change was needed: the role is a word in an existing column. An older Lumen does not know the word
`guest`, though, and its user list fails on it. **Before going back, change the role of every Guest account or
disable and re-create it.** Then delete `outputs/guests/`; the older version ignores it.
