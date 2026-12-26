# Playback

The annotated video of a recording has a time line on **Events & Review**, **Detection & Tracking**, and **Live Monitoring →
Recorded playback**.

- Every observation is a mark with a letter: Z zone entry, R restricted zone, P phone, H helmet or vest, A absence, I
  inactivity. "Open in review" goes to the chosen one.
- **In the video** is the time in the source. **At the site** is real time and only appears if the recording has a trusted
  clock. They are never mixed.
- Stretches without any analyzed picture are hatched and named below.

| Key | What it does |
|---|---|
| Arrow keys on the time line | Moves by 0.1 seconds, Page up and Page down by more |
| N, P | Next and previous observation |
| K | Play or pause |

## Next to the original

"Compare with original" shows both at the same moment of the source. The annotated video has fewer pictures, may begin later,
and may leave stretches out, so both are tied together by the times in `frames.jsonl`. If the picture count and those times do
not fit, there is no time line and no comparison, only the video, with the reason.

The original has no blur and no boxes. It needs the new right `runs:original` (engineers and administrators) and the camera.
It is only offered if the file is an MP4 in Lumen's upload or data folder and its size and picture rate are those of the
analyzed file. Lumen does not compare the whole content of the file. Live cameras keep no original.

Both files are served by the existing evidence address, each with its own right. While somebody watches, the browser asks every
10 seconds whether that is still allowed, and lets go of the video if not. Until then, seconds the browser already loaded can
still play.

## The last seconds of the live camera

Off by default:

```
LUMEN_LIVE_REPLAY_SECONDS=10
```

Up to 30. People who may watch the camera live and also watch recordings get a button for the last seconds. It is the same
picture as the live view, kept only in memory (at most 64 MB) and sent through the same address. It is emptied when the
camera stops, when another one starts, and when pictures stop coming. Nothing is written to a file. It exists for the camera
of the Windows computer that runs Lumen, not for cameras of a Linux worker or for visitors.

## For other parts of Lumen

```python
render_playback(repository, run, key="my_page", focus=event_id)   # one player per page
timing_of(run, annotated_path).video(source_second)               # second in the annotated video
original_of(run, context, settings)                               # (path, None) or (None, reason)
```

New: permission `runs:original`, `issue_evidence` in `evidence_media.py`, and the setting above. No stored data changed.

## Going back

Set `LUMEN_LIVE_REPLAY_SECONDS=0` for the live part. For the time line, call `render_evidence_media` again where
`render_playback` is called now.
